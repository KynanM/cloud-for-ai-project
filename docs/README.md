# Which document do I need?

You do not have to read this folder from start to end. Two documents are enough to understand the
project; the rest is evidence that you can look up.

## Read these first

1. [../README.md](../README.md): what the project does, how to try it, the results
2. [defense.md](defense.md): how the code is organised, seven functions to read, and every choice with
   its reason

## Look up when you need it

| Question | Document |
|---|---|
| How do I ask for an advice, and what does an error mean? | [usage.md](usage.md) |
| Which bookings are accepted, refused or left out? | [inputcontract.md](inputcontract.md) |
| How do the parts of the code work together? | [architectuur.md](architectuur.md) |
| How does the service get on Render? | [deployment.md](deployment.md) |
| Why Render? | [adr/0001-waar-het-draait.md](adr/0001-waar-het-draait.md) |
| How good is the model, and where does it fail? | [model.md](model.md) |
| Which three metrics, and how are they connected? | [metrics.md](metrics.md) |
| How do I test, train or repeat the research? | [ontwikkelen.md](ontwikkelen.md) |

## Background: the evidence behind the choices

Only needed to check a figure. The API does not need any of this.

| Subject | Document |
|---|---|
| Every option that was compared, with its figures (still in Dutch) | [justification.md](justification.md) |
| What is known on the decision date | [besliscontract.md](besliscontract.md), [label_beschikbaarheid.md](label_beschikbaarheid.md), `feature_beschikbaarheid.csv` |
| The euros: assumptions and estimates | [business_assumptions.md](business_assumptions.md), [business_roi.md](business_roi.md) |
| Speed and cost | [softwaremetric.md](softwaremetric.md), [optimalisaties.md](optimalisaties.md), [costs.md](costs.md) |
| How to measure the real value in a hotel | [shadow_protocol.md](shadow_protocol.md) |
| Which figure in a text comes from which file (checked by the tests) | `evidence_register.csv`, `evidence_semantic.csv` |
