import matplotlib.pyplot as plt

def show(original, segmented, title):
    plt.figure(figsize=(8, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(segmented, cmap="jet")
    plt.title(title)
    plt.axis("off")

    plt.tight_layout()
    plt.show()