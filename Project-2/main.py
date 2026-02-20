from src.load_data import download_dataset, load_images
from src.preprocessing import preprocess_image
from src.kmeans_segmentation import kmeans_segment
from src.fcm_segmentation import fcm_segment
from src.evaluation import boundary_accuracy
from src.utils import show

dataset_path = download_dataset()

images = load_images(dataset_path, split="TRAIN", limit=3)

for i, img in enumerate(images):
    lab = preprocess_image(img)

    kmeans_res = kmeans_segment(lab)
    fcm_res = fcm_segment(lab)

    acc = boundary_accuracy(kmeans_res, fcm_res)

    print(f"[Image {i+1}] Boundary Accuracy (K-Means vs FCM): {acc:.4f}")

    show(img, kmeans_res, "K-Means Segmentation")
    show(img, fcm_res, "Fuzzy C-Means Segmentation")