# =========================
# REFRESHED MODEL LOGIC
# =========================
# IMPORTS
# =========================
import sys
import os
import torch
import torch.nn.functional as F
from fastapi import FastAPI,File,UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import io
import base64

# =========================
# LOAD MODEL
# =========================
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_definition import FishDiseaseModel

# =========================
# FASTAPI INIT
# =========================
app = FastAPI()

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_methods=["*"],
	allow_headers=["*"],
)

# =========================
# CLASS LABELS
# =========================
class_names = [
	"Bacterial Red disease",
	"Bacterial diseases - Aeromoniasis",
	"Bacterial gill disease",
	"Fungal diseases Saprolegniasis",
	"Healthy Fish",
	"NOT_FISH",
	"Parasitic diseases",
	"Viral diseases White tail disease"
]

device = torch.device("cpu")

# =========================
# LOAD TRAINED MODEL
# =========================
model = FishDiseaseModel(len(class_names))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "..", "best_fish_model.pth")

# Download model if not found (useful for cloud deployments since model is ignored in Git)
if not os.path.exists(model_path):
	import urllib.request
	download_url = os.environ.get("MODEL_DOWNLOAD_URL")
	if download_url:
		print(f"Model not found locally. Downloading from {download_url}...")
		try:
			urllib.request.urlretrieve(download_url, model_path)
			print("Model downloaded successfully!")
		except Exception as e:
			raise RuntimeError(f"Failed to download model weights: {e}")
	else:
		print("WARNING: Model weights not found and MODEL_DOWNLOAD_URL is not set!")

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# =========================
# IMAGE TRANSFORM
# =========================
transform = transforms.Compose([
	transforms.Resize((224,224)),
	transforms.ToTensor(),
	transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# =========================
# GRADCAM HOOKS
# =========================
activations = None
gradients = None

def forward_hook(module,input,output):
	global activations
	activations = output

def backward_hook(module,grad_input,grad_output):
	global gradients
	gradients = grad_output[0]

model.backbone.layer4.register_forward_hook(forward_hook)
model.backbone.layer4.register_full_backward_hook(backward_hook)

# =========================
# GRADCAM FUNCTION
# =========================
def generate_gradcam(input_tensor,class_idx):
	global activations,gradients

	activations = None
	gradients = None

	input_tensor = input_tensor.clone().detach().requires_grad_(True)

	output = model(input_tensor)

	model.zero_grad()
	output[0][class_idx].backward()

	if activations is None or gradients is None:
		raise Exception("GradCAM failed")

	grads = gradients[0].cpu().detach().numpy()
	acts = activations[0].cpu().detach().numpy()

	weights = np.mean(grads,axis=(1,2))
	cam = np.zeros(acts.shape[1:],dtype=np.float32)

	for i,w in enumerate(weights):
		cam += w*acts[i]

	cam = np.maximum(cam,0)

	if cam.max()!=0:
		cam = cam/cam.max()

	cam = cv2.resize(cam,(224,224))
	return cam

# =========================
# ROUTES
# =========================
@app.get("/")
def home():
	return {"status":"backend running"}

# =========================
# PREDICT API
# =========================
@app.post("/predict")
async def predict(file:UploadFile=File(...)):
	try:
		contents = await file.read()
		image = Image.open(io.BytesIO(contents)).convert("RGB")

		input_tensor = transform(image).unsqueeze(0)

		# ---- Prediction ----
		with torch.no_grad():
			output = model(input_tensor)
			probs = F.softmax(output,dim=1)
			confidence,pred = torch.max(probs,1)

		pred_class = class_names[pred.item()]
		conf_score = float(confidence.item()*100)

		# ---- Safety Threshold (RE-ENABLED) ----
		if conf_score < 65.0:
			pred_class = "NOT_FISH"

		# ---- Image Encoding ----
		img_np = np.array(image)
		img_resized = cv2.resize(img_np,(224,224))

		_,buffer = cv2.imencode(".jpg",img_resized)
		img_base64 = base64.b64encode(buffer).decode()

		# ---- Top 3 ----
		top3_vals,top3_idxs = torch.topk(probs,3)
		top3 = []

		for i in range(3):
			top3.append([
				class_names[top3_idxs[0][i].item()],
				float(top3_vals[0][i].item()*100)
			])

		# ---- Disease Check ----
		is_disease = pred_class not in ["Healthy Fish","NOT_FISH"]

		gradcam_base64 = ""
		infected_base64 = ""

		# ---- GradCAM ----
		if is_disease:
			try:
				cam = generate_gradcam(input_tensor,pred.item())

				heatmap = cv2.applyColorMap(np.uint8(255*cam),cv2.COLORMAP_JET)
				heatmap = cv2.cvtColor(heatmap,cv2.COLOR_BGR2RGB)

				overlay = cv2.addWeighted(img_resized,0.6,heatmap,0.4,0)

				mask = np.uint8(cam>0.4)
				contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

				infected = overlay.copy()

				if contours:
					c = max(contours,key=cv2.contourArea)
					x,y,w,h = cv2.boundingRect(c)
					cv2.rectangle(infected,(x,y),(x+w,y+h),(0,255,0),3)

				_,b1 = cv2.imencode(".jpg",overlay)
				gradcam_base64 = base64.b64encode(b1).decode()

				_,b2 = cv2.imencode(".jpg",infected)
				infected_base64 = base64.b64encode(b2).decode()

			except Exception as e:
				print("GradCAM error:",str(e))

		return {
			"predicted_class":pred_class,
			"confidence":conf_score,
			"image":img_base64,
			"gradcam":gradcam_base64,
			"infected":infected_base64,
			"top3":top3
		}

	except Exception as e:
		return {"error":str(e)}