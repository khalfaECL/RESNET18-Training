import { useEffect, useMemo, useState } from "react";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

const groupByTask = (models) => {
  return models.reduce((acc, model) => {
    const key = model.task || "other";
    if (!acc[key]) acc[key] = [];
    acc[key].push(model);
    return acc;
  }, {});
};

export default function App() {
  const [models, setModels] = useState([]);
  const [samples, setSamples] = useState([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedSample, setSelectedSample] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    const fetchInit = async () => {
      try {
        const [modelsRes, samplesRes] = await Promise.all([
          fetch(`${API_BASE}/models`),
          fetch(`${API_BASE}/samples`),
        ]);
        const modelsJson = await modelsRes.json();
        const samplesJson = await samplesRes.json();

        const modelsList = modelsJson.models || [];
        setModels(modelsList);
        setSamples(samplesJson.samples || []);

        const firstAvailable = modelsList.find((m) => m.available) || modelsList[0];
        if (firstAvailable) setSelectedModel(firstAvailable.id);
      } catch (err) {
        setError("Failed to load API metadata.");
      }
    };

    fetchInit();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const groupedModels = useMemo(() => groupByTask(models), [models]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setSelectedSample(null);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError("");
  };

  const handleSampleClick = (sample) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setSelectedSample(sample.name);
    setPreviewUrl(`${API_BASE}${sample.url}`);
    setResult(null);
    setError("");
  };

  const runInference = async () => {
    if (!selectedModel || (!selectedFile && !selectedSample)) {
      setError("Select a model and an image first.");
      return;
    }

    setStatus("loading");
    setError("");

    try {
      let response;
      if (selectedSample) {
        response = await fetch(
          `${API_BASE}/predict/sample?model_id=${selectedModel}&sample=${encodeURIComponent(
            selectedSample
          )}&top_k=5`,
          { method: "POST" }
        );
      } else {
        const formData = new FormData();
        formData.append("file", selectedFile);
        response = await fetch(
          `${API_BASE}/predict?model_id=${selectedModel}&top_k=5`,
          {
            method: "POST",
            body: formData,
          }
        );
      }

      if (!response.ok) {
        const errJson = await response.json();
        throw new Error(errJson.detail || "Inference failed");
      }

      const data = await response.json();
      setResult(data);
      setStatus("done");
    } catch (err) {
      setError(err.message || "Inference failed.");
      setStatus("idle");
    }
  };

  const clearSelection = () => {
    if (previewUrl && previewUrl.startsWith("blob:")) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setSelectedSample(null);
    setPreviewUrl("");
    setResult(null);
    setError("");
  };

  return (
    <div className="app">
      <header className="hero">
        <div>
          <p className="eyebrow">CIFAR Forge</p>
          <h1>Custom CNNs, quantized, and explained.</h1>
        <p className="lead">
          Upload an image or choose a sample, then compare the custom CNNs you built with
          pretrained baselines and the quantized variant.
        </p>
        </div>
        <div className="stats">
          <div>
            <span className="stat-label">Models</span>
            <span className="stat-value">{models.length}</span>
          </div>
          <div>
            <span className="stat-label">Samples</span>
            <span className="stat-value">{samples.length}</span>
          </div>
        </div>
      </header>

      <main className="layout">
        <section className="panel">
          <h2>Choose a model</h2>
          {Object.entries(groupedModels).map(([task, entries]) => (
            <div key={task} className="model-group">
              <p className="group-title">{task.toUpperCase()}</p>
              <select
                value={selectedModel}
                onChange={(event) => setSelectedModel(event.target.value)}
              >
                {entries.map((model) => (
                  <option
                    key={model.id}
                    value={model.id}
                    disabled={!model.available}
                  >
                    {model.name}
                    {!model.available ? " (missing weights)" : ""}
                  </option>
                ))}
              </select>
            </div>
          ))}
          <p className="hint">
            Pick any model to run inference.
          </p>
        </section>

        <section className="panel">
          <h2>Pick an image</h2>
          <div className="upload">
            <input type="file" accept="image/*" onChange={handleFileChange} />
            <button className="ghost" type="button" onClick={clearSelection}>
              Clear
            </button>
          </div>
          <div className="samples">
            {samples.map((sample) => (
              <button
                key={sample.name}
                type="button"
                className="sample"
                onClick={() => handleSampleClick(sample)}
              >
                <img src={`${API_BASE}${sample.url}`} alt={sample.name} />
                <span>{sample.name}</span>
              </button>
            ))}
          </div>
          <div className="preview">
            {previewUrl ? <img src={previewUrl} alt="Preview" /> : <p>No image selected.</p>}
          </div>
        </section>

        <section className="panel result">
          <h2>Run inference</h2>
          <button className="primary" type="button" onClick={runInference} disabled={status === "loading"}>
            {status === "loading" ? "Running..." : "Analyze image"}
          </button>
          {error && <p className="error">{error}</p>}
          {result && (
            <div className="result-card">
              <div className="result-meta">
                <div>
                  <span>Model</span>
                  <strong>{result.model_name}</strong>
                </div>
                <div>
                  <span>Inference</span>
                  <strong>{result.inference_ms} ms</strong>
                </div>
                <div>
                  <span>Size</span>
                  <strong>{result.size_mb ? `${result.size_mb} MB` : "-"}</strong>
                </div>
              </div>
              <ul>
                {result.top_k.map((item) => (
                  <li key={item.label}>
                    <span>{item.label}</span>
                    <span>{(item.score * 100).toFixed(2)}%</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </main>

      <section className="panel explain">
        <h2>How the CIFAR10 CNNs are built</h2>
        <p className="hint">
          This section documents the custom CNNs you created in the notebook. It includes the
          full architecture, the training recipe, and the quantized variant used for size reduction.
        </p>
        <div className="explain-single">
          <h3>1) Model architecture (basic + deep)</h3>
          <p>
            The project includes two CNN variants. The basic model is a compact two-convolution
            network, while the deep model adds a third convolution and dropout for better generalization.
          </p>
          <div className="code-cell">
            <div className="code-cell-header">In [1]:</div>
            <pre>
              <code>{`# Basic CNN (model_cifar)
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Deep CNN (model2_cifar)
class Net2(nn.Module):
    def __init__(self):
        super(Net2, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 64)
        self.fc3 = nn.Linear(64, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x`}</code>
            </pre>
          </div>

          <h3>2) Training recipe</h3>
          <p>
            The training setup mirrors the notebook: SGD optimizer, a fixed learning rate,
            and a small batch size. A validation split is used to monitor generalization.
          </p>
          <div className="code-cell">
            <div className="code-cell-header">In [2]:</div>
            <pre>
              <code>{`# Data transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# Optimizer & loss
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop settings
n_epochs = 30
batch_size = 20
valid_size = 0.2`}</code>
            </pre>
          </div>

          <h3>3) Quantized model 2 (INT8)</h3>
          <p>
            Post-training quantization compresses the deep CNN to INT8 to reduce file size.
            This uses the quantized weights already saved as a separate artifact.
          </p>
          <div className="code-cell">
            <div className="code-cell-header">In [3]:</div>
            <pre>
              <code>{`import copy
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

qconfig = Int8DynamicActivationInt8WeightConfig()
quantized_model2 = copy.deepcopy(model2)
quantize_(quantized_model2, qconfig)

# Saved as: quantized_model2_cifar.pt`}</code>
            </pre>
          </div>
        </div>
      </section>

      <footer className="footer">
        <p>
          Built for academic exploration: CNN design, quantization, and live inference.
        </p>
      </footer>
    </div>
  );
}
