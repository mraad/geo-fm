# GeoFM explained

How well can a model estimate house values in northern California using examples from the rest of the state? GeoFM asks questions like this by hiding the answers for part of a map. It gives the model information about those locations, collects its predictions, and checks them against the values that were hidden.

The project compares a **foundation model** with a geographic method in ArcGIS. A foundation model has already learned patterns from many datasets. The one used here, TabDPT, can read a table of examples and make a prediction for a new row. In the housing study, each row describes a census block group. Its columns include location, income, housing age, and the median house value that the model must predict.

## How geography enters a prediction

Nearby places often share conditions. Two soil samples from the same river reach may have similar zinc levels because they share a history of flooding. This tendency is known as **Tobler’s first law of geography**. It gives us a reason to test whether nearby observations deserve more weight. It does not tell us how much weight to give them.

GeoFM uses the same pretrained TabDPT model for two kinds of question:

| Question | Example | How GeoFM answers |
| --- | --- | --- |
| How much? | What is the zinc concentration at this site? | TabDPT predicts a number. This is called **regression**. |
| How likely? | What is the chance that this Chicago establishment fails an inspection? | TabDPT predicts a probability. A second model estimates the probability from nearby examples, giving closer sites more weight. This is **binary classification**, a prediction with two possible outcomes. |

For the yes-or-no questions, the tested rule gives the local estimate 90% of the weight and TabDPT 10%. For example, if the local estimate is 30% and TabDPT estimates 50%, the combined estimate is 32%. For numeric questions, GeoFM uses TabDPT directly. [How the project tested the blend](../results/nested-blend/README.md)

## How the comparison works

The reference method is **Geographically Weighted Regression (GWR)**. It fits a local relationship around each place. For example, the relationship between income and house value can differ between northern and southern California. The project runs GWR through ArcPy, the Python interface to ArcGIS. Both methods receive the same training locations. Both must predict the same hidden observations. The observed outcomes determine which method made smaller errors.

<img src="../results/contiguous-tabdpt/regions.png" width="670" alt="Four maps divide Ecuador landslide sites, Meuse soil samples, Chicago inspections, and California housing observations into southern, middle, and northern bands.">

Each color marks a region withheld as a group. To test northern California, for example, the models receive house values from the middle and south. They receive information about northern locations, but their northern house values stay hidden until scoring. The test then rotates through the other regions. [Maps and regional results](../results/contiguous-tabdpt/README.md)

## What the tests found

The team fixed the prediction rule before testing it on four additional datasets: landslides in Ecuador, soil zinc along the Meuse River, food inspections in Chicago, and housing in California. GeoFM had lower overall prediction error than ArcGIS GWR on **all four datasets**. It won 18 of 20 individual test groups. In the larger geographic bands shown above, it won 11 of 12 regions. Southern California was the exception. [Four-dataset comparison](../results/external-tabdpt/README.md) · [Larger-region test](../results/contiguous-tabdpt/README.md)

California shows why the project also looks at a map of the errors. In the original five-group test, the foundation model missed median house values by **$53,189 on average**. GWR missed by **$69,677**. Yet the foundation model’s errors clustered more strongly. If it underestimated one location, nearby locations were more likely to show a similar error.

<img src="../results/external-tabdpt/california-residuals.png" width="650" alt="Side-by-side California maps show where GWR and TabDPT underestimated house values in red or overestimated them in blue. Both maps use the same dollar scale.">

Red means the observed value was higher than the prediction. Blue means it was lower. A cluster of one color shows where a model repeatedly missed in the same direction. The team tried correcting TabDPT with errors from nearby training sites. That increased both the average dollar error and the clustering, so the project kept the original housing model. [California correction experiment](../results/california-correction/README.md)

## What else the project studies

Two related studies ask different geographic questions. One estimates water depth at North Sea wells from measurements at other wells. The other uses monthly counts to forecast whether Chicago locations will develop persistent or intensifying crime hot spots. Those studies have their own tests. The four-dataset result above applies to predicting numbers and yes-or-no outcomes at held-out locations. [Illustrated technical overview](overview.md) · [Dataset guide](datasets.md)
