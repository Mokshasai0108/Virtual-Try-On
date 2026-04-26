import os
from PIL import Image

def make_transparent(img_path):
    try:
        img = Image.open(img_path).convert("RGBA")
        datas = img.getdata()
        newData = []
        for item in datas:
            # If it's very white, make it transparent
            if item[0] > 240 and item[1] > 240 and item[2] > 240:
                newData.append((255, 255, 255, 0))
            else:
                newData.append(item)
        img.putdata(newData)
        img.save(img_path)
        print(f"Processed {img_path}")
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

if __name__ == "__main__":
    eyewear_dir = os.path.join("assets", "eyewear")
    if os.path.exists(eyewear_dir):
        for f in os.listdir(eyewear_dir):
            if f.endswith(".png"):
                make_transparent(os.path.join(eyewear_dir, f))
