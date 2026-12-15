def load_data(path, n):
    images = []
    labels = []
    with open(path) as f:
        for _ in range(n):
            values = next(f).strip().split(",")
            labels.append(int(values[0]))
            # scale to 0-1 so weighted sums stay small and sigmoid doesnt saturate
            images.append([int(v) / 255 for v in values[1:]]) 

    return images, labels
