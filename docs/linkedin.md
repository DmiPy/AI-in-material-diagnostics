During a university team project, my classmates and I explored whether acoustic signals could help identify a defective sprocket. We worked with 440 WAV files from two receivers and compared supervised classification with anomaly detection.

Revisiting the project, I wanted to know how much the result depended on the part we tested. A one-class SVM trained on three healthy sprockets achieved ROC AUC scores from 0.797 to 1.000 against the fourth healthy sprocket and one defective part.

My biggest takeaway was the difference between 440 files and five physical specimens. The next experiment I would run is to test on additional defective sprockets.
