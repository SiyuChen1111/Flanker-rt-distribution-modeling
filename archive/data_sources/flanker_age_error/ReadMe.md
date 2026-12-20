# ReadMe

This repo should contain everything that is necessary to reproduce the results from the paper. However, we haven't actually tried this from scratch, so let us know if there are issues!

Data for Experiment 1 (Stroop & Simon) are in 2012_7. Data for Experiment 2 (Flanker) are in GermineFlanker. 

The first thing you want to run is LoadData.R. This imports all the data and cleans it. It takes a few hours to run, so it's not something you want to have to repeat. The cleaned data get saved in R format.

Information about the experiment structure is in Trials.csv (Exp. 1) and flankerTrials.csv (Exp. 2). This isn't documented, but it shouldn't be too hard to work out, particularly if you read the code for LoadData.R.

ErbHartshorneCogControl_Final.Rmd will create a report. It reads in the output of LoadData.R. It assumes you have at least 7 cores available for running analyses (you can adjust this) and even then it takes about 10-12 hrs to run. This is why the paper itself is not written in RMarkdown (rerunning the analyses is not something you want to do on a regular basis). 