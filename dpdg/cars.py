from scipy.io import loadmat


def load_cars(folder):
    dev = folder / "devkit"
    names = loadmat(dev / "cars_meta.mat", simplify_cells=True)["class_names"].tolist()
    paths, labels, flags, boxes = [], [], [], []
    for train, filename, size in [
        (True, dev / "cars_train_annos.mat", 8144),
        (False, folder / "cars_test_annos_withlabels.mat", 8041),
    ]:
        rows = loadmat(filename, simplify_cells=True)["annotations"]
        assert len(rows) == size
        for i, r in enumerate(rows, 1):
            assert r["fname"] == f"{i:05d}.jpg"
            paths.append(folder / ("cars_train" if train else "cars_test") / r["fname"])
            labels.append(r["class"] - 1)
            flags.append(train)
            boxes.append([r[k] for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")])
    return names, paths, labels, flags, boxes
