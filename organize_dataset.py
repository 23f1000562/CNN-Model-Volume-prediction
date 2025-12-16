import os
import shutil

# FOLDER WHERE YOUR RAW IMAGES ARE STORED
SRC = "all_images"   # change to your folder name

# OUTPUT DATASET FOLDER
DST = "dataset"

# ORDER OF VOLUMES (23 volumes)
volumes = [
    0.25, 0.5, 0.75,
    1.0, 1.5, 2.0, 2.5,
    3.0, 3.5, 4.0, 4.5,
    5.0, 6.0, 7.0, 8.0,
    9.0, 10.0, 11.0, 12.0,
    13.0, 14.0, 15.0, 16.0
]

# Create destination structure
if not os.path.exists(DST):
    os.mkdir(DST)

for vol in volumes:
    os.makedirs(os.path.join(DST, str(vol)), exist_ok=True)

# Sort images
images = sorted([f for f in os.listdir(SRC) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

# Check count
expected = len(volumes) * 4
if len(images) != expected:
    print("❌ ERROR: Image count mismatch!")
    print("Expected:", expected)
    print("Found:", len(images))
    exit()

print("Images found:", len(images))

# Distribute images
index = 0
for vol in volumes:
    vol_folder = os.path.join(DST, str(vol))

    for i in range(4):
        src_path = os.path.join(SRC, images[index])
        dst_path = os.path.join(vol_folder, f"img{i+1}.jpg")

        shutil.copy(src_path, dst_path)
        index += 1

print("\n✅ Dataset successfully organized!")
print("📂 Output folder:", DST)
