import os
import google_auth_httplib2
import google_auth_oauthlib
import googleapiclient.discovery
import googleapiclient.errors
import googleapiclient.http
import subprocess
import google.generativeai as genai
import torch
import os
import elevenlabs
import shutil
from diffusers import DiffusionPipeline
import torch
from diffusers import StableDiffusionPipeline
import torch

import os
from elevenlabs import ElevenLabs
import cv2
import numpy as np
import os
import subprocess
from pydub import AudioSegment

scripts = ["scriptgenerate.py", "videogenerate.py", "run.py"]


for script in scripts:
    with open(script) as f:
        exec(f.read()) 