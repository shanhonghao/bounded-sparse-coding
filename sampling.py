"""Appendix B.1. Reproduce the image split and the 16 x 16 patch locations."""
import numpy as np

images = """
imk00050.iml imk00149.iml imk00161.iml imk00355.iml imk00392.iml imk00510.iml
imk00676.iml imk00720.iml imk00733.iml imk00784.iml imk00801.iml imk00805.iml
imk00817.iml imk00838.iml imk00839.iml imk00881.iml imk00902.iml imk00952.iml
imk01002.iml imk01063.iml imk01074.iml imk01114.iml imk01129.iml imk01144.iml
imk01151.iml imk01253.iml imk01285.iml imk01318.iml imk01324.iml imk01348.iml
imk01407.iml imk01412.iml imk01686.iml imk01736.iml imk01737.iml imk01743.iml
imk01750.iml imk01780.iml imk01784.iml imk01792.iml imk01812.iml imk01848.iml
imk01853.iml imk01861.iml imk01874.iml imk01914.iml imk01927.iml imk01932.iml
imk01941.iml imk01977.iml imk02062.iml imk02065.iml imk02099.iml imk02154.iml
imk02172.iml imk02202.iml imk02232.iml imk02328.iml imk02383.iml imk02398.iml
imk02443.iml imk02473.iml imk02564.iml imk02580.iml imk02615.iml imk02617.iml
imk02634.iml imk02643.iml imk02700.iml imk02711.iml imk02721.iml imk02739.iml
imk02760.iml imk02762.iml imk02896.iml imk03023.iml imk03061.iml imk03089.iml
imk03096.iml imk03137.iml imk03175.iml imk03235.iml imk03344.iml imk03348.iml
imk03391.iml imk03437.iml imk03449.iml imk03555.iml imk03558.iml imk03646.iml
imk03664.iml imk03667.iml imk03677.iml imk03683.iml imk03689.iml imk03708.iml
imk03751.iml imk03761.iml imk03766.iml imk03798.iml imk03827.iml imk03875.iml
imk03924.iml imk03932.iml imk03936.iml imk04031.iml imk04073.iml imk04141.iml
imk04163.iml imk04171.iml
""".split()


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


order = generator(0).permutation(len(images))
train_images = sorted(images[i] for i in order[:100])
test_images = sorted(images[i] for i in order[100:])


def draw(names, count, seed):
    """Zero-based image index within the split, top row and left column after cropping."""
    rng = generator(seed)
    stops = (len(names), 1020 - 16 + 1, 1532 - 16 + 1)
    columns = [rng.integers(stop, size=count, dtype=np.int32) for stop in stops]
    return np.column_stack(columns).astype(np.int64)


train_coords = draw(train_images, 200_000, 0)
test_coords = draw(test_images, 20_000, 1)
