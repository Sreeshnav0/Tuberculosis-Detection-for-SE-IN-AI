import os
import shutil
import glob

# Find the latest generated image in the artifacts directory
# The artifacts directory is usually where the agent runs or a specific path.
# I will look for logo*.png in the current directory and subdirectories?
# Actually, the tool output gives the path. I'll rely on the tool output from the previous step.
# But since I can't see the output yet, I'll write a script that looks for the file.

# Assuming the artifact is saved in the working directory or a known artifacts location?
# The prompt says: "All browser interactions are automatically recorded and saved as WebP videos to the artifacts directory."
# "The resulting image will be saved as an artifact for use."
# It usually saves to the current working directory or the specific artifacts path.

# I'll try to find 'logo*.png' and move it to 'static/logo.png'.

def move_logo():
    # Search in current dir and typical artifact dirs
    candidates = glob.glob('**/*logo*.png', recursive=True)
    
    # Filter out static/logo.png itself if it exists
    candidates = [c for c in candidates if 'static\\logo.png' not in c and 'static/logo.png' not in c]
    
    if not candidates:
        print("No logo image found to move.")
        return

    # Pick the most recent one
    latest_logo = max(candidates, key=os.path.getctime)
    
    target_dir = os.path.join(os.getcwd(), 'static')
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        
    target_path = os.path.join(target_dir, 'logo.png')
    
    shutil.copy2(latest_logo, target_path)
    print(f"Moved {latest_logo} to {target_path}")

if __name__ == "__main__":
    move_logo()
