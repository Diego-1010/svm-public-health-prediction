Support vector machines (SVM) can yield valuable insights for all types of public policy issues, and even real public health data can often be difficult to interpret. The topic focuses on the public health sector to predict whether a neighborhood is likely to have a low or high vaccination uptake based on simulated community-level variables.
To predict whether a neighborhood has a high or low vacation rate (binary), two factors were used. One trust was in the public health officials, and the second was hospitalization records. The dataset consisted of 200 simulated neighborhoods using NumPy. 

The SVM model was trained using an 80/20 training test split, which is a bit more common, and for more testing data to test on unseen data. The GridsearchCV function was used for optimizing the model. This function tunes the cost and kernel width parameters through cross-validation. 


The tuned SVM model achieved 97.5% accuracy with only one misclassification out of the 40 neighborhoods in the test set. With a misclassification rate of 2.5%.
Meaning there is pretty good model certainty when predicting which neighborhoods are at greatest risk for low vaccination rates. 
A benefit to the model is that it correctly identifies all low vaccination rate neighborhoods while only having some small amount of false negatives, which is better than missing a low vaccine uptake area. 
According to the split, low vaccination neighborhoods were identified with 100% accuracy, while high vaccination rate neighborhoods were identified 91.7% of the time. 


Stakeholder Summary

This analysis used simulated community data to predict which neighborhoods are likely to have low vaccination rates. The key factors simulated how much residents trust local public health officials and the hospitalization rate in the area. With these two variables combined, they give a model that could predict the likelihood of a neighborhood having a low or high vaccination rate.
The prediction results were highly accurate, correctly predicting nearly every case with one exception. For the public health department, these results show that the data accurately predict where high-risk areas are that will not have high uptake and where targeted campaigns are needed.
In these high-risk areas, outreach to inform citizens about vaccine benefits, having information sections, or adjusting additional resources to areas of need can bridge the gap between healthier vaccinated communities and underserved communities. Health department officials can improve coverage and increase public trust through these results. 
