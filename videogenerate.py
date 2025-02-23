import cv2
import numpy as np
import os
import subprocess
from pydub import AudioSegment

def get_audio_duration(audio_file):
    """ Returns the duration of an audio file in seconds using pydub """
    audio = AudioSegment.from_file(audio_file)
    return len(audio) / 1000.0  # Convert to seconds

def apply_zoom_effect(image, zoom_factor=1.1, steps=10):
    """ Applies a zoom-in effect on an image over multiple frames. """
    height, width, _ = image.shape
    frames = []
    
    for i in range(steps):
        scale = 1 + (zoom_factor - 1) * (i / (steps - 1))
        new_width, new_height = int(width * scale), int(height * scale)
        
        resized = cv2.resize(image, (new_width, new_height))
        cropped = resized[
            (new_height - height) // 2 : (new_height + height) // 2,
            (new_width - width) // 2 : (new_width + width) // 2
        ]
        
        frames.append(cropped)
    
    return frames

def create_video(image_folder, audio_file, output_file="output_video.mp4", fps=24):
    """
    Creates a video from images with animations and adds an audio track using OpenCV and FFmpeg.
    """

    # Get sorted image list
    images = sorted([img for img in os.listdir(image_folder) if img.endswith((".png", ".jpg", ".jpeg"))])
    
    if not images:
        print("No images found in the folder!")
        return

    # Get audio duration
    audio_duration = get_audio_duration(audio_file)
    total_frames = int(audio_duration * fps)
    frames_per_image = max(1, total_frames // len(images))  # Prevent division by zero

    # Load the first image to get dimensions
    first_image = cv2.imread(os.path.join(image_folder, images[0]))
    height, width, _ = first_image.shape

    # Define the video codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter("temp_video.mp4", fourcc, fps, (width, height))

    # Process each image with animation effects
    for i, img_name in enumerate(images):
        img_path = os.path.join(image_folder, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"Error loading image: {img_name}")
            continue

        img = cv2.resize(img, (width, height))

        # Apply fade-in transition
        fade_frames = min(10, frames_per_image // 5)
        if i > 0:
            for alpha in np.linspace(0, 1, fade_frames):
                blend = cv2.addWeighted(first_image, 1 - alpha, img, alpha, 0)
                video_writer.write(blend)

        # Apply zoom effect
        zoom_frames = apply_zoom_effect(img, zoom_factor=1.2, steps=frames_per_image - 2 * fade_frames)
        for frame in zoom_frames:
            video_writer.write(frame)

        # Apply fade-out transition
        for alpha in np.linspace(1, 0, fade_frames):
            blend = cv2.addWeighted(img, alpha, first_image, 1 - alpha, 0)
            video_writer.write(blend)

        first_image = img

    video_writer.release()

    # Use FFmpeg to add audio
    ffmpeg_command = [
        "ffmpeg", "-y", "-i", "temp_video.mp4", "-i", audio_file,
        "-c:v", "copy", "-c:a", "aac", "-strict", "experimental", output_file
    ]
    subprocess.run(ffmpeg_command)

    # Clean up temporary video file
    os.remove("temp_video.mp4")
    print(f"✅ Video saved as {output_file}")

# Example usage
image_folder = "images"
audio_file = "story.mp3"
create_video(image_folder, audio_file)
