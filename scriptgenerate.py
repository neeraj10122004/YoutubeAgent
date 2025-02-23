import google.generativeai as genai
import torch
import os
import elevenlabs
import shutil
from diffusers import DiffusionPipeline
import torch

# Define the image folder
image_folder = "images"

# Ensure the images folder exists
if not os.path.exists(image_folder):
    os.makedirs(image_folder)

# Remove existing images
for filename in os.listdir(image_folder):
    file_path = os.path.join(image_folder, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)


# Configure API key
genai.configure(api_key="AIzaSyDEWge2PzWvKDCLHkPFhD4xdsvB7GPSqss")

# Define the prompt for story generation
story_prompt = "Generate a completely original, one-minute story with a clear beginning, middle, and end. Each story should be unique, avoiding clichés and ensuring fresh ideas, characters, and settings. The narrative must be vivid, engaging, and immersive, featuring an intriguing character and a strong central idea. Introduce an unexpected twist, an imaginative setting, or an unusual conflict to keep the story unpredictable. Ensure a satisfying resolution while maintaining originality in every response."

# Generate the story
model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content(story_prompt,generation_config={
        "temperature": 0.7,  # Controls creativity (0 = deterministic, 1 = highly random)
        "max_output_tokens": 200  # Limits response length
    })
story = response.text

# Define the prompt for background image description
image_prompt = f"""
Based on the following story, generate a detailed background image description that visually represents its essence. 
Focus on the setting, atmosphere, and key visual elements that enhance the mood. 
Ensure the description is vivid, immersive, and suitable for use as a backdrop in digital art or illustrations. 
and the discription should be very short < 77 tokens
Here is the story: {story}
"""

# Generate the background image description
response = model.generate_content(image_prompt)
img_description = response.text
from diffusers import StableDiffusionPipeline
import torch

pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/sdxl-turbo",
      # ✅ Ensure float32 variant is loaded
)

pipe.to("cpu")  # Change to "cuda" if you have a GPU

# Check if model is actually using float32
print(f"Model dtype: {pipe.unet.dtype}") 
image = pipe(img_description).images[0]
image_path = os.path.join(image_folder, "flux-dev.png")
image.save(image_path)

print(f"New image saved at: {image_path}")




import os
from elevenlabs import ElevenLabs


api_key = "sk_b46cba3e331600a4481371b9a9301dad9dfd0a67691a04e6"


if not api_key:
    raise ValueError("API key is missing. Please set ELEVENLABS_API_KEY.")



client = ElevenLabs(api_key=api_key)

# Generate the audio (returns a generator)
audio_stream = client.generate(
    text=story,
    voice="7S3KNdLDL7aRgBVRQb1z",
    model="eleven_monolingual_v1",
)

# Define audio file path
audio_path = "story.mp3"

# Delete existing audio file if it exists
if os.path.exists(audio_path):
    os.remove(audio_path)

# Save the audio correctly (iterate over the generator)
with open(audio_path, "wb") as f:
    for chunk in audio_stream:
        f.write(chunk)

print(f"Story audio saved at: {audio_path}")
