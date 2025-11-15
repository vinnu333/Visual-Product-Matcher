import os
def list_images(folder):
    exts = {'.jpg','.jpeg','.png','.bmp'}
    return [os.path.join(folder,f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts]
