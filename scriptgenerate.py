import google.generativeai as genai
import torch
import os
import elevenlabs
import shutil
from diffusers import DiffusionPipeline
import torch
import requests
import random

image_folder = "images"


if not os.path.exists(image_folder):
    os.makedirs(image_folder)


for filename in os.listdir(image_folder):
    file_path = os.path.join(image_folder, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)



genai.configure(api_key="AIzaSyDEWge2PzWvKDCLHkPFhD4xdsvB7GPSqss")


subreddit = "technology"
headers = {"User-Agent": "tech-news-app"}
url = f"https://www.reddit.com/r/{subreddit}/top.json?t=day&limit=10"

context_of_story = ""
while True :
    response = requests.get(url, headers=headers)

    if response.status_code == 200:
        posts = response.json()["data"]["children"]
        post = random.choice(posts)["data"]
        title = post["title"]
        link = "https://www.reddit.com" + post["permalink"]
    
        print(f"\n🎲 Random Trending Tech News from r/{subreddit} 🎲")
        print(f"- {title} \n")
        context_of_story = title
        break
    else:
        print(f"Failed to fetch data from r/{subreddit}")



story_prompt = f"Generate a completely original, one-minute story based on the following context: {context_of_story}. Ensure a clear beginning, middle, and end, with a unique narrative that avoids clichés. The story should be vivid, immersive, and engaging, featuring an intriguing character and a strong central idea. Incorporate an unexpected twist, an imaginative setting, or an unusual conflict to keep the story unpredictable. Ensure a satisfying resolution while maintaining originality. Adapt the tone, style, and elements of the story to align with the given context."


model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content(story_prompt,generation_config={
        "temperature": 0.7,  
        "max_output_tokens": 200 
    })
story = response.text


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
