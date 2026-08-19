import os
import shutil

root = os.path.abspath(os.path.dirname(__file__))
src_dir = os.path.join(root, 'src', 'assets', 'images')
dst_dir = os.path.join(root, 'frontend', 'src', 'assets', 'images')
os.makedirs(dst_dir, exist_ok=True)
for name in ['titli.jpg', 'rajdip.jpg', 'rudranell.jpg']:
    src = os.path.join(src_dir, name)
    dst = os.path.join(dst_dir, name)
    if not os.path.exists(src):
        raise FileNotFoundError(f'Missing source image: {src}')
    shutil.copy2(src, dst)
    print('copied', name)
print('dst contents:', os.listdir(dst_dir))
