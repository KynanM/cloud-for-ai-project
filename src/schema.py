"""What the data should look like, defined with Pandera.

Two schemas, because at prediction time the answer is not known yet:

- INPUT_DATA: a booking as the booking system exports it, at the decision date
- TRAINING: the same export, plus the final status from which the label is derived

Per column: which type, which range, which values are allowed, may it be empty?
The raw export contains known errors (Non Refund, adr of 0 or less, zero nights). The schema lets
those through, because they are in the real data. clean() removes them.
"""

import pandera.pandas as pa

from .dates import arrival_date

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

# The allowed values per categorical column. One place: the schemas below and the API
# (src/serving/api.py, Booking) both use these lists.
HOTELS = ["City Hotel", "Resort Hotel"]
MEALS = ["BB", "HB", "FB", "SC", "Undefined"]
SEGMENTS = [
    "Online TA",
    "Offline TA/TO",
    "Groups",
    "Direct",
    "Corporate",
    "Complementary",
    "Aviation",
    "Undefined",
]
CHANNELS = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
ROOM_TYPES = list("ABCDEFGHLP")
DEPOSITS = ["No Deposit", "Refundable", "Non Refund"]
CUSTOMER_TYPES = ["Transient", "Transient-Party", "Contract", "Group"]

# A room price per night, in euro. No hotel in Lisbon or the Algarve asks 10,000 euro per
# night. For most rows this catches an export in cents.
ADR_PER_ROW = [pa.Check.lt(10_000)]
# In days. The booking system does not take bookings more than three years ahead.
LEAD_TIME_PER_ROW = [pa.Check.in_range(0, 3 * 365)]
# In nights, for the weekend nights and for the week nights. The longest stay in the export has 50
# week nights; more than a year is a typing error, and a huge number breaks the date arithmetic.
MAX_STAY = 365
STAY_PER_ROW = [pa.Check.in_range(0, MAX_STAY)]

INPUT_DATA = pa.DataFrameSchema(
    {
        "hotel": pa.Column(str, pa.Check.isin(HOTELS)),
        "lead_time": pa.Column(int, LEAD_TIME_PER_ROW),
        "arrival_date_year": pa.Column(int, pa.Check.ge(2015)),
        "arrival_date_month": pa.Column(str, pa.Check.isin(MONTHS)),
        "arrival_date_day_of_month": pa.Column(int, pa.Check.in_range(1, 31)),
        "stays_in_weekend_nights": pa.Column(int, STAY_PER_ROW),
        "stays_in_week_nights": pa.Column(int, STAY_PER_ROW),
        "adults": pa.Column(int, pa.Check.ge(0)),
        # A few empty values in the export, hence float. The pipeline fills them in.
        "children": pa.Column(float, pa.Check.ge(0), nullable=True),
        "babies": pa.Column(int, pa.Check.ge(0)),
        "meal": pa.Column(str, pa.Check.isin(MEALS)),
        # Not a feature, only for the check per group. A country code, sometimes empty.
        "country": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{2,3}$"), nullable=True),
        "market_segment": pa.Column(str, pa.Check.isin(SEGMENTS)),
        "distribution_channel": pa.Column(str, pa.Check.isin(CHANNELS)),
        "is_repeated_guest": pa.Column(int, pa.Check.isin([0, 1])),
        "previous_cancellations": pa.Column(int, pa.Check.ge(0)),
        "previous_bookings_not_canceled": pa.Column(int, pa.Check.ge(0)),
        "reserved_room_type": pa.Column(str, pa.Check.isin(ROOM_TYPES)),
        "deposit_type": pa.Column(str, pa.Check.isin(DEPOSITS)),
        "customer_type": pa.Column(str, pa.Check.isin(CUSTOMER_TYPES)),
        # An id, not a number. Empty means: booked without an agent. Float because some are empty.
        "agent": pa.Column(float, pa.Check.ge(0), nullable=True),
        "adr": pa.Column(float, ADR_PER_ROW),
    },
    # Every column can be valid on its own while the date does not exist: 31 February
    checks=pa.Check(
        lambda df: arrival_date(df, invalid_becomes_empty=True).notna(),
        error="arrival date does not exist (e.g. 31 February)",
    ),
    strict=False,
    name="HotelBookings",
)


def input_schema(cfg: dict) -> pa.DataFrameSchema:
    """INPUT_DATA for this config: `country` is only required if the model uses it."""
    if cfg["features"]["use_country"]:
        return INPUT_DATA
    return INPUT_DATA.update_column("country", required=False)


# On the whole training set you can also look at the distribution, not only per row.
# A unit that shifts (cents, weeks) often stays within the range per row, but the median gives
# it away. Not at prediction time: one booking has no distribution.
ADR_MEDIAN = pa.Check(
    lambda s: 20 <= s.median() <= 500, error="median of adr is not between 20 and 500 euro"
)
LEAD_TIME_MEDIAN = pa.Check(
    lambda s: 20 <= s.median() <= 365,
    error="median of lead_time is not between 20 and 365 days",
)

# The label itself: 37% cancels in the export. An export that by accident holds only the
# cancellations, or only the guests who checked out, passes every check per row. The share does
# not. A model trained on 100% cancellations advises the maximum every night.
SHARE_CANCELLATIONS = pa.Check(
    lambda s: 0.20 <= (s != "Check-Out").mean() <= 0.50,
    error="share of cancellations and no-shows is not between 20 and 50%",
)

TRAINING = INPUT_DATA.update_columns(
    {
        "adr": {"checks": [*ADR_PER_ROW, ADR_MEDIAN]},
        "lead_time": {"checks": [*LEAD_TIME_PER_ROW, LEAD_TIME_MEDIAN]},
    }
).add_columns(
    {
        "reservation_status": pa.Column(
            str, [pa.Check.isin(["Check-Out", "Canceled", "No-Show"]), SHARE_CANCELLATIONS]
        ),
        "reservation_status_date": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d{2}-\d{2}$")),
    }
)

# What src.predict returns: one row per hotel-night. Checked before it is written or sent
# back, so an invalid advice never leaves the system.
ADVICE = pa.DataFrameSchema(
    {
        "hotel": pa.Column(str, pa.Check.isin(HOTELS)),
        "night": pa.Column(pa.DateTime),
        "bookings": pa.Column(int, pa.Check.gt(0)),
        "expected": pa.Column(float, pa.Check.ge(0)),
        "variance": pa.Column(float, pa.Check.ge(0)),
        "maximum": pa.Column(int, pa.Check.ge(0)),
        "k": pa.Column(int, pa.Check.ge(0)),
    },
    checks=pa.Check(lambda df: (df["k"] <= df["maximum"]).all(), error="k exceeds the maximum"),
    unique=["hotel", "night"],
    strict=False,
    coerce=False,
    name="Advice",
)
