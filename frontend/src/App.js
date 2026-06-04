import React, { useState, useMemo } from "react";
import axios from "axios";
import "./App.css";

function App() {
	const [file, setFile] = useState(null);
	const [previewUrl, setPreviewUrl] = useState(null);
	const [result, setResult] = useState(null);
	const [loading, setLoading] = useState(false);
	const [inputKey, setInputKey] = useState(Date.now());

	// Generate persistent swimming fishes
	const fishes = useMemo(() => {
		const fishColors = ["#0077b6", "#d81159", "#e65c00", "#2e7d32", "#8e24aa"];
		return Array.from({ length: 12 }).map((_, i) => ({
			id: i,
			top: `${Math.random() * 85 + 5}%`,
			size: `${Math.random() * 25 + 25}px`,
			delay: `${Math.random() * -30}s`,
			duration: `${Math.random() * 18 + 12}s`,
			opacity: Math.random() * 0.25 + 0.12,
			color: fishColors[i % fishColors.length],
			direction: Math.random() > 0.5 ? "swim-right" : "swim-left"
		}));
	}, []);

	// Generate persistent rising bubbles
	const bubbles = useMemo(() => {
		return Array.from({ length: 30 }).map((_, i) => ({
			id: i,
			left: `${Math.random() * 95}%`,
			size: `${Math.random() * 10 + 6}px`,
			delay: `${Math.random() * -20}s`,
			duration: `${Math.random() * 8 + 8}s`
		}));
	}, []);

	const handleUpload = (e) => {
		const selectedFile = e.target.files[0];
		if (selectedFile) {
			setFile(selectedFile);
			// Prevent memory leaks by revoking the old URL
			if (previewUrl) {
				URL.revokeObjectURL(previewUrl);
			}
			setPreviewUrl(URL.createObjectURL(selectedFile));
		}
	};

	const clearForm = () => {
		setFile(null);
		setResult(null);
		if (previewUrl) {
			URL.revokeObjectURL(previewUrl);
		}
		setPreviewUrl(null);
		setInputKey(Date.now());
	};

	const predict = async () => {
		if (!file) return;

		setLoading(true);

		const formData = new FormData();
		formData.append("file", file);

		try {
			const apiBaseUrl = process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";
			const res = await axios.post(`${apiBaseUrl}/predict`, formData);

			if (res.data.error) {
				alert(res.data.error);
				setLoading(false);
				return;
			}

			setResult(res.data);
		} catch (err) {
			alert("Backend connection failed");
		}

		setLoading(false);
	};

	const isDisease = result &&
		!["Healthy Fish", "NOT_FISH"].includes(result.predicted_class);

	return (
		<div className="app">
			{/* ANIMATED BACKGROUND */}
			<div className="ocean-bg">
				{bubbles.map((b) => (
					<div
						key={b.id}
						className="bubble"
						style={{
							left: b.left,
							width: b.size,
							height: b.size,
							animationDelay: b.delay,
							animationDuration: b.duration
						}}
					/>
				))}
				{fishes.map((f) => (
					<div
						key={f.id}
						className={`fish ${f.direction}`}
						style={{
							top: f.top,
							width: f.size,
							animationDelay: f.delay,
							animationDuration: f.duration,
							opacity: f.opacity,
							color: f.color
						}}
					>
						<svg className="fish-svg" viewBox="0 0 100 50" fill="currentColor">
							<path d="M10,25 C30,10 70,10 85,25 C70,40 30,40 10,25 Z" />
							<path className="fish-tail" d="M85,25 L98,13 L93,25 L98,37 Z" />
							<circle cx="22" cy="20" r="2.5" fill="#fff" />
						</svg>
					</div>
				))}
			</div>

			{/* NAVBAR */}
			<div className="navbar">
				<h2>FishGuard: Intelligent Fish Disease Prediction</h2>
			</div>

			{/* MAIN CARD */}
			<div className="container">
				<p className="subtitle">
					Upload Fish Image
				</p>

				{/* UPLOAD */}
				<div className="upload-box">
					<input key={inputKey} type="file" onChange={handleUpload} accept="image/*" />
					{previewUrl ? (
						<div className="preview-container">
							<img src={previewUrl} alt="Selected Preview" className="upload-preview" />
							<p className="file-name">{file ? file.name : "Selected File"}</p>
						</div>
					) : (
						<p>Drag & Drop or Click to Upload</p>
					)}
				</div>

				<div className="button-group">
					<button className="predict-btn" onClick={predict} disabled={!file || loading}>
						{loading ? "Analyzing..." : "Predict"}
					</button>
					{(file || result) && (
						<button className="clear-btn" onClick={clearForm}>
							Clear
						</button>
					)}
				</div>

				{/* RESULT */}
				{result && (
					<div className="result">
						<div className="result-header">
							<h2>{result.predicted_class}</h2>

							<div className="confidence">
								{result.confidence
									? result.confidence.toFixed(2) + "%"
									: "N/A"}
							</div>
						</div>

						{isDisease ? (
							<>
								<div className="cards">
									<div className="card-box">
										<h4>Uploaded Image</h4>
										<img src={`data:image/jpeg;base64,${result.image}`} alt="" />
									</div>

									<div className="card-box">
										<h4>Grad-CAM</h4>
										<img src={`data:image/jpeg;base64,${result.gradcam}`} alt="" />
									</div>

									<div className="card-box">
										<h4>Infected Area</h4>
										<img src={`data:image/jpeg;base64,${result.infected}`} alt="" />
									</div>
								</div>

								<div className="top3">
									<h3>Top Predictions</h3>
									{result.top3.map((item, index) => (
										<div className="top-item" key={index}>
											<span>{item[0]}</span>
											<span>{item[1].toFixed(2)}%</span>
										</div>
									))}
								</div>
							</>
						) : (
							<div className="no-disease">
								No disease detected
							</div>
						)}
					</div>
				)}
			</div>
		</div>
	);
}

export default App;