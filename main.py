"""
Student ID: 2584563
Fullname  : Kaan Mert Ağyol
"""
import os
import cv2 as cv
import numpy as np
from enum import Enum
from typing import Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots

"""
    I defined an Enum class to represent the three classes of lego plates (1x1, 1x2, 2x2)
    and a mapping from these labels to integer indices for use in the K-NN model.
"""
class Label(Enum):
    ONE_X_ONE = "Plate_1x1"
    ONE_X_TWO = "Plate_1x2"
    TWO_X_TWO = "Plate_2x2"

LABEL_MAP = {
    Label.ONE_X_ONE: 0,
    Label.ONE_X_TWO: 1,
    Label.TWO_X_TWO: 2,
}
LABEL_NAMES = [label.value for label in Label]


"""
    Feature Extraction: For each image, I extract the main contour and compute a set of shape features.
    These include:
        - Area              : The number of pixels in the contour.
        - Aspect Ratio      : The ratio of the longer side to the shorter side of the minimum area rectangle.
        - Extent            : The ratio of the contour area to the area of the bounding rectangle.
        - Solidity          : The ratio of the contour area to the area of its convex hull.
        - Normalised Area   : The contour area divided by the total image area.
        - Normalised W & H  : The width and height of the bounding rectangle divided by the image dimensions.
        - Compactness       : A measure of how compact the shape is, calculated as (perimeter^2) / area.
        - Hu Moments        : A set of 7 invariant momentss

    To sum up, I have 15 features per image (8 shape features + 7 hu moments).

    Why I selected these ? 

    Because, each image contains a lego plate only and the main differences between classes are their shapes and sizes.
    So, I focused on extracting features that capture the geometric properties of the contours, which are likely to be the most discriminative for this classification task.

    Convex hull and solidity are useful for capturing the overall shape and how much it fills its convex hull, which can help differentiate between the classes.

    Also, I tought that counting blobs in image maybe distinctive feature because of every cell of a lego plate is a square and it has a circular bump on top.
    
    1*1 has 1 bump.
    1*2 has 2 bumps.
    2*2 has 4 bumps.

    before providing images to blob detector I applied binary thresholding and candy detector,
    however, results were not good and I decided to not use blob counting as a feature,
    because of rotation blob deetector could not properly detect blobs and it was giving different counts for same class.

    In addition after doing some research I found HoG (Gradient of Histogram) features and I thought it could be useful for this task)
    but it gives very high dimensional feature vector and it poisineed the model
    after removing it and using only shape features and Hu moments, model performance increased significantly.

    @params: img is type of cv.typing.MatLike which is a type for OpenCV images
    @return: n-dimensional feature vector.
"""
def proposed_features(img: cv.typing.MatLike) -> Optional[np.ndarray]:

    """
        According to my observations and research results, providing binary masks to contour detection gives more accurate contours.
        So, I applied a simple binary threshold to create a binary mask of the image before finding contours.
    """
    _, binary_mask = cv.threshold(img, 1, 255, cv.THRESH_BINARY)

    """
        Contour Detection:
            It basically detects the continuous curvers that bound the shape in the image.
            Then, I tought that this algorithm can assist to me while extracting shape features,
            Espacially, area is most weighted feature in my case.

            Why I selected contour area as a feature ?

            1*1 = 1 m^2
            1*2 = 2 m^2
            2*2 = 4 m^2
    """
    contours, _ = cv.findContours(binary_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    main_contour = max(contours, key=cv.contourArea)
    area         = cv.contourArea(main_contour)
    if area == 0:
        return None

    """
        I compute the minimum area rectangle that can enclose the contour to get the width and height for aspect ratio and extent calculations.
    """
    rect           = cv.minAreaRect(main_contour)
    rect_w, rect_h = rect[1]

    """
        Aspect Ratio:
            Always Long / Short, so 1x2 gives ~2.0, 1x1 and 2x2 give ~1.0
            Bigger side divided by smaller side, if smaller side is zero, aspect ratio is set to zero to prevent division by zero.

        Extent:
            Extent is the ratio of contour area to bounding rectangle area, 
            if bounding rectangle area is zero, extent is set to zero to prevent division by zero.
    """
    aspect_ratio = (max(rect_w, rect_h) / min(rect_w, rect_h)) if min(rect_w, rect_h) > 0 else 0
    extent       = area / (rect_w * rect_h) if (rect_w * rect_h) > 0 else 0

    """
        Convex Hull:
            After doing some research, I encountered the concept of convex hull.
            That algorithm basically takes the contour and creates a convex shape that can enclose the contour.
            Then, I calculate the area of this convex hull and use it to compute solidity, 
            which is the ratio of contour area to convex hull area. This can help differentiate between the classes 
            based on how much the shape fills its convex hull.
    """
    hull      = cv.convexHull(main_contour)
    hull_area = cv.contourArea(hull)
    solidity  = area / hull_area if hull_area > 0 else 0

    perimeter   = cv.arcLength(main_contour, True)
    compactness = (perimeter ** 2) / area if area > 0 else 0

    norm_w    = max(rect_w, rect_h) / max(img.shape[1], img.shape[0])
    norm_h    = min(rect_w, rect_h) / min(img.shape[1], img.shape[0])
    norm_area = area / (img.shape[0] * img.shape[1])

    """
        Hu Moments:
            Hu moments are a set of 7 invariant moments that are calculated from the contour's spatial moments.
            The most significant property of Hu moments is being invariant to image transformations.

            In this project, I examined the images and observed that probably augmentation appliled to images.
            So this algorithm is critical for me.
    """
    moments    = cv.moments(main_contour)
    hu_moments = cv.HuMoments(moments).flatten()
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)

    shape_features = np.array(
        [area, aspect_ratio, extent, solidity, norm_area, norm_w, norm_h, compactness],
        dtype=np.float32,
    )

    # In total, I have 15 features (8 shape features + 7 Hu moments)
    return np.concatenate([shape_features, hu_moments]).astype(np.float32)


"""
    Histogram features: For each image, I compute a normalized intensity histogram with 256 bins.
    Each bin represents the frequency of pixels at that intensity level, normalized by the total
    number of pixels. This gives a 256-dimensional feature vector per image.
"""
def hist_features(image: cv.typing.MatLike) -> np.ndarray:

    """
        According to official OpenCV documentation, cv.calcHist is like that:
        def calcHist( images: Sequence[MatLike], channels: Sequence[int], mask: MatLike | None, histSize: Sequence[int], ranges: Sequence[float], hist: MatLike | None = ..., accumulate: bool = False) -> Mat
        
        1th Param -> image 
        2th Param -> channels (The images are grayscale so 0)
        3th Param -> mask (None, we want histogram of whole image)
        4th Param -> histSize (number of bins, 256 for intensity histogram)
        5th Param -> ranges (intensity range, 0 to 256 for grayscale images)
    """
    hist = cv.calcHist([image], [0], None, [256], [0, 256])
    hist = hist.flatten().astype(np.float32)
    hist /= (hist.sum() + 1e-10)
    return hist


"""
    In order to make the code more modular and easier to maintain,
    I created this function to load the data for a given split (train, test, validation).
    It returns both proposed_features and hist_features for each image.
"""
def loadPart(split: str):
    proposed_features_list, hist_features_list, labels = [], [], []

    for label in Label:
        folder = f"./{label.value}/{split}/"

        if not os.path.exists(folder):
            print(f"Folder couldn't be found: {folder}")
            continue

        for filename in sorted(os.listdir(folder)):
            image = cv.imread(os.path.join(folder, filename), cv.IMREAD_GRAYSCALE)
            
            if image is None:
                continue
            
            proposed_feat = proposed_features(image)
            hist_feat     = hist_features(image)
            
            if proposed_feat is None:
                continue
            
            proposed_features_list.append(proposed_feat)
            hist_features_list.append(hist_feat)
            labels.append(LABEL_MAP[label])

    if not proposed_features_list:
        raise RuntimeError(f"No data loaded for: '{split}'. Check your folder structure.")

    return (
        np.array(proposed_features_list, dtype=np.float32),
        np.array(hist_features_list,     dtype=np.float32),
        np.array(labels,                 dtype=np.int32),
    )


"""
    Normalization is crucial for K-NN because it relies on distance calculations.
    If features are on different scales, K-NN may give more weight to features with larger
    ranges, which can lead to poor performance.

    Which formula I used for normalization ?

        Z-Score Normalization (Standardization): X' = (X - μ) / σ

    Why I selected this normalization method ?

        To be honest, according to my past experience I tought min-max normalization can be more effective,
        but I observed that in every projects in Github or articles about K-NN implementation they used Z-Score normalization,
        So I directly implemented Z-Score normalization and it worked very well for this project.

    In addition to Z-Score normalization, I apply feature weights to give more importance to
    the most discriminative shape features (aspect_ratio, norm_area, norm_w, norm_h).
"""
def normalizeProposedFeature(train_x, test_x, validation_x):
    average            = train_x.mean(axis=0)
    standard_deviation = train_x.std(axis=0)
    standard_deviation[standard_deviation == 0] = 1

    train_x      = (train_x      - average) / standard_deviation
    test_x       = (test_x       - average) / standard_deviation
    validation_x = (validation_x - average) / standard_deviation

    weight     = np.ones(train_x.shape[1], dtype=np.float32)
    weight[1]  = 3.0   # aspect_ratio
    weight[4]  = 5.0   # norm_area (lego plates have very different areas, so I wanted to give more importance to this feature)
    weight[5]  = 2.0   # norm_w
    weight[6]  = 2.0   # norm_h

    train_x      = train_x      * weight
    test_x       = test_x       * weight
    validation_x = validation_x * weight

    return train_x, test_x, validation_x


"""
    Histogram features are also normalized with Z-Score normalization.
"""
def normalizeHistogramFeature(train_x, test_x, validation_x) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    average            = train_x.mean(axis=0)
    standard_deviation = train_x.std(axis=0)
    standard_deviation[standard_deviation == 0] = 1

    train_x      = (train_x      - average) / standard_deviation
    test_x       = (test_x       - average) / standard_deviation
    validation_x = (validation_x - average) / standard_deviation

    return train_x, test_x, validation_x


"""
    I used OpenCV's built-in K-NN implementation for training the model.
    The function takes the training and validation features/labels, evaluates k in {1, 3, 5, 7, 9}
    on the validation set, plots the validation accuracy curve, and returns the best K value.
"""
def training(train_x, train_y, validation_x, validation_y) -> Tuple[int, go.Figure]:

    k_values        = [1, 3, 5, 7, 9]
    accuracy_values = []
    best_k          = k_values[0] 
    best_accuracy   = 0.0

    for k in k_values:
        knn = cv.ml.KNearest.create()
        knn.setDefaultK(k)
        knn.setIsClassifier(True)
        knn.train(train_x, cv.ml.ROW_SAMPLE, train_y.reshape(-1, 1))

        _, results, _, _ = knn.findNearest(validation_x, k)
        predictions      = results.flatten().astype(np.int32)
        accuracy         = np.sum(predictions == validation_y) / len(validation_y) * 100

        accuracy_values.append(accuracy)

        if accuracy > best_accuracy:
            best_accuracy, best_k = accuracy, k

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=k_values, y=accuracy_values,
        mode="lines+markers",
        line=dict(color="steelblue", width=2),
        marker=dict(size=8),
        name="Validation Accuracy"
    ))
    figure.add_vline(
        x=best_k,
        line=dict(color="crimson", dash="dash", width=1.5),
        annotation_text=f"Best k={best_k} ({accuracy_values[k_values.index(best_k)]:.1f}%)",
        annotation_position="top right"
    )
    figure.update_layout(
        title="Validation Accuracy vs k",
        xaxis_title="k",
        yaxis_title="Accuracy (%)",
        xaxis=dict(tickvals=k_values),
        yaxis=dict(range=[60, 105]),
        template="plotly_white"
    )

    print(f"Best k={best_k} ({best_accuracy:.2f}%)")
    return best_k, figure


"""
    The testing function takes the best K value (returned by training), trains a final K-NN model
    on the combined train+validation set, evaluates it on the test set, and displays the results.
"""
def testing(best_k, train_x, train_y, validation_x, validation_y, test_x, test_y, feature_name: str = "Proposed") -> Tuple[go.Figure, np.ndarray]:

    totalClasses = len(Label)

    # Combine train and validation sets for final training
    all_x = np.concatenate([train_x, validation_x], axis=0)
    all_y = np.concatenate([train_y, validation_y], axis=0)

    knn = cv.ml.KNearest.create()
    knn.setDefaultK(best_k)
    knn.setIsClassifier(True)
    knn.train(all_x, cv.ml.ROW_SAMPLE, all_y.reshape(-1, 1))

    _, results, _, _ = knn.findNearest(test_x, best_k)
    predictions      = results.flatten().astype(np.int32)

    correct  = np.sum(predictions == test_y) # Count only correct predictions for accuracy calculation
    accuracy = correct / len(test_y) * 100   # Accuracy calculation

    print(f"{feature_name} k={best_k}  {correct}/{len(test_y)}  accuracy={accuracy:.2f}%")

    # Build confusion matrix
    confusionMatrix = np.zeros((totalClasses, totalClasses), dtype=np.int32)
    for true_label, predicted_label in zip(test_y, predictions):
        confusionMatrix[true_label][predicted_label] += 1

    figure = go.Figure()
    figure.add_trace(go.Heatmap(
        z=confusionMatrix.tolist(),
        x=LABEL_NAMES,
        y=LABEL_NAMES,
        colorscale="Blues",
        showscale=True,
    ))
    figure.update_layout(
        title=f"Test Confusion Matrix  ({feature_name}, k={best_k}, Acc: {accuracy:.1f}%)",
        xaxis_title="Predicted",
        yaxis_title="True",
        template="plotly_white",
    )
    figure.update_xaxes(tickangle=15)

    return figure, confusionMatrix


def plotGraphics(best_k, test_x, test_y) -> go.Figure:
    palette = {0: "#e63946", 1: "#2a9d8f", 2: "#457b9d"}
    figure  = go.Figure()

    for class_index, class_name in enumerate(LABEL_NAMES):
        mask = test_y == class_index
        figure.add_trace(go.Scatter(
            x=test_x[mask, 0],
            y=test_x[mask, 1],
            mode="markers",
            marker=dict(color=palette[class_index], size=7, opacity=0.75, line=dict(color="white", width=0.5)),
            name=class_name,
        ))

    figure.update_layout(
        title=f"Feature Set  (feature 0 vs 1, k={best_k})",
        xaxis_title="Feature 0 (area)",
        yaxis_title="Feature 1 (aspect ratio)",
        template="plotly_white",
        legend_title="Class",
    )

    return figure


def save_as_npy(array, filename):
    os.makedirs("./outputs", exist_ok=True)
    np.save(f"./outputs/{filename}", array)

def load(filename):
    path = f"./outputs/{filename}"
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return None
    return np.load(path)


"""
    Combines all 6 figures into a 2x3 grid and saves as results.png.
"""
def saveGraphics(
    figure_val_proposed:  go.Figure,
    figure_cm_proposed:   go.Figure,
    cm_proposed:          np.ndarray,
    figure_fs_proposed:   go.Figure,
    figure_val_hist:      go.Figure,
    figure_cm_hist:       go.Figure,
    cm_hist:              np.ndarray,
    figure_fs_hist:       go.Figure,
):
    combined = make_subplots(
        rows=2, cols=3,
        subplot_titles=[
            "Validation Accuracy (Proposed)",    "Confusion Matrix (Proposed)",  "Feature Set (Proposed)",
            "Validation Accuracy (Histogram)",   "Confusion Matrix (Histogram)", "Feature Set (Histogram)",
        ],
    )

    sub_figures = [
        (figure_val_proposed, 1, 1),
        (figure_cm_proposed,  1, 2),
        (figure_fs_proposed,  1, 3),
        (figure_val_hist,     2, 1),
        (figure_cm_hist,      2, 2),
        (figure_fs_hist,      2, 3),
    ]

    for source_figure, row, col in sub_figures:
        for trace in source_figure.data:
            combined.add_trace(trace, row=row, col=col)

    # Subplot axis index: (row=1,col=2) → axis 2, (row=2,col=2) → axis 5
    # make_subplots numbers axes left-to-right, top-to-bottom: 1,2,3,4,5,6
    def addConfusionMatrixAnnotations(confusionMatrix, axisIndex):
        xref = f"x{axisIndex}" if axisIndex > 1 else "x"
        yref = f"y{axisIndex}" if axisIndex > 1 else "y"
        annotations = []
        for rowIdx in range(confusionMatrix.shape[0]):
            for colIdx in range(confusionMatrix.shape[1]):
                annotations.append(dict(
                    x=LABEL_NAMES[colIdx],
                    y=LABEL_NAMES[rowIdx],
                    text=str(confusionMatrix[rowIdx, colIdx]),
                    xref=xref,
                    yref=yref,
                    showarrow=False,
                    font=dict(color="black", size=13),
                ))
        return annotations

    annotations  = addConfusionMatrixAnnotations(cm_proposed, axisIndex=2)
    annotations += addConfusionMatrixAnnotations(cm_hist,     axisIndex=5)

    combined.update_layout(
        template="plotly_white",
        height=900,
        width=1800,
        showlegend=False,
        annotations=list(combined.layout.annotations) + annotations,
    )

    combined.write_image("results.png", scale=2)
    print("\nresults.png saved.")


def main():
    print("Loading data...")
 
    proposedTrainFeatures, histTrainFeatures, trainLabels = loadPart("train")
    proposedTestFeatures,  histTestFeatures,  testLabels  = loadPart("test")
    proposedValFeatures,   histValFeatures,   valLabels   = loadPart("validation")
 
    print("\nProposed Train Features")
    print(f"train={proposedTrainFeatures.shape[0]}  test={proposedTestFeatures.shape[0]}  val={proposedValFeatures.shape[0]}  features={proposedTrainFeatures.shape[1]}")
 
    print("\nHistogram Train Features")
    print(f"train={histTrainFeatures.shape[0]}  test={histTestFeatures.shape[0]}  val={histValFeatures.shape[0]}  features={histTrainFeatures.shape[1]}")



    """
        I save the extracted features and labels to disk as .npy files for future use.
    """
    npyFileMap = {
        "proposed_features_training.npy"   : proposedTrainFeatures,
        "proposed_features_testing.npy"    : proposedTestFeatures,
        "proposed_features_validation.npy" : proposedValFeatures,
        "hist_features_training.npy"       : histTrainFeatures,
        "hist_features_testing.npy"        : histTestFeatures,
        "hist_features_validation.npy"     : histValFeatures,
        "labels_training.npy"              : trainLabels,
        "labels_testing.npy"               : testLabels,
        "labels_validation.npy"            : valLabels,
    }
 
    for fileName, featureArray in npyFileMap.items():
        save_as_npy(featureArray, fileName)
 
    proposedTrainFeatures = load("proposed_features_training.npy")
    proposedTestFeatures  = load("proposed_features_testing.npy")
    proposedValFeatures   = load("proposed_features_validation.npy")
    histTrainFeatures     = load("hist_features_training.npy")
    histTestFeatures      = load("hist_features_testing.npy")
    histValFeatures       = load("hist_features_validation.npy")
    trainLabels           = load("labels_training.npy")
    testLabels            = load("labels_testing.npy")
    valLabels             = load("labels_validation.npy")

    print("\nProposed Features")
    proposedTrainNorm, proposedTestNorm, proposedValNorm = normalizeProposedFeature(proposedTrainFeatures, proposedTestFeatures, proposedValFeatures)
 
    bestKProposed, figureValAccuracyProposed = training(proposedTrainNorm, trainLabels, proposedValNorm, valLabels)
    figureConfusionMatrixProposed, cmProposed = testing(bestKProposed, proposedTrainNorm, trainLabels, proposedValNorm, valLabels, proposedTestNorm, testLabels, feature_name="Proposed")
    figureFeatureSpaceProposed               = plotGraphics(bestKProposed, proposedTestNorm, testLabels)
 
    print("\nHistogram Features")
    histTrainNorm, histTestNorm, histValNorm = normalizeHistogramFeature(histTrainFeatures, histTestFeatures, histValFeatures)
 
    bestKHistogram, figureValAccuracyHistogram = training(histTrainNorm, trainLabels, histValNorm, valLabels)
    figureConfusionMatrixHistogram, cmHistogram = testing(bestKHistogram, histTrainNorm, trainLabels, histValNorm, valLabels, histTestNorm, testLabels, feature_name="Histogram")
    figureFeatureSpaceHistogram                = plotGraphics(bestKHistogram, histTestNorm, testLabels)
 
    saveGraphics(
        figureValAccuracyProposed, figureConfusionMatrixProposed, cmProposed, figureFeatureSpaceProposed,
        figureValAccuracyHistogram, figureConfusionMatrixHistogram, cmHistogram, figureFeatureSpaceHistogram,
    )
 
 
if __name__ == "__main__":
    main()