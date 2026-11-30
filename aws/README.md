# AWS Lambda Export — Historical XGBoost Integration

**Current project owner and maintainer: Raj Namdev.** The material below is a
historical integration record and is not attributed as part of the current
LightGBM serving implementation.

## Current status

The AWS material documents a prior XGBoost deployment, executed on
2026-07-27 and subsequently torn down. It is not a currently running service.
The deployment code and technical notes are retained, but the raw deployment
log and screenshots are not included because they expose cloud account and
resource identifiers. They do not describe an available AWS endpoint.

Stage 6 selected **LightGBM**, while
[`export_for_lambda.py`](export_for_lambda.py) validates that the metadata
declares `best_model="XGBoost"` and that the fitted regressor is an
`XGBRegressor`. The exporter therefore does **not** support the current Stage
6 champion. Although the exporter uses the configurable artifact directory
from `pipeline_lib.py`, pointing it at the Stage 6 directory does not bypass
that model-family check.

Do not treat the commands below or the historical parity evidence as
validation of the Stage 6 LightGBM model or as instructions for deploying the
current champion. Updating the exporter and re-establishing inference parity
for another model family is separate work.

## Historical design

The earlier XGBoost path exported the booster as JSON and serialized fitted
feature/preprocessing state separately, then rebuilt the feature vector in a
small Lambda handler. The recorded deployment log reports a parity check
against that historical sklearn pipeline. The implementation and evidence
remain in this directory for reference.

The archived flow used S3, Lambda, and API Gateway. Its AWS resources were
deleted in the documented teardown; no live AWS endpoint is asserted here.
Cost depends on current AWS pricing, usage, region, and account eligibility,
so historical free-tier assumptions should not be used as a deployment cost
guarantee.

## License and data

The project code is covered by the repository's MIT license. The project owner
has confirmed the necessary permissions to distribute the associated materials.
Kaggle competition data remains subject to the [competition
rules](https://www.kaggle.com/c/demand-forecasting-kernels-only/rules) and
[Kaggle Terms of Use](https://www.kaggle.com/terms); the MIT license does not
apply to that data.
