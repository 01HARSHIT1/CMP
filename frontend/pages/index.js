import { useEffect, useMemo, useState } from "react";
import ImageGrid from "../components/ImageGrid";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

function withApiBase(images) {
  return (images || []).map((path) => `${API_BASE}${path}`);
}

export default function HomePage() {
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const [createForm, setCreateForm] = useState({
    character_name: "",
    prompt: "",
    negative_prompt: "",
  });
  const [characterImages, setCharacterImages] = useState([]);
  const [selectedBestImages, setSelectedBestImages] = useState([]);
  const [createdCharacterName, setCreatedCharacterName] = useState("");
  const [trainingJobId, setTrainingJobId] = useState("");
  const [trainingStatus, setTrainingStatus] = useState("");
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [trainingLogs, setTrainingLogs] = useState("");

  const [generateForm, setGenerateForm] = useState({
    prompt: "",
    character_name: "",
    negative_prompt: "",
    mode: "fast",
    num_images: 1,
    num_inference_steps: 20,
    guidance_scale: 6.5,
  });
  const [panelImages, setPanelImages] = useState([]);

  const [referenceForm, setReferenceForm] = useState({
    prompt: "",
    character_name: "",
    negative_prompt: "",
    control_mode: "canny",
    strictness: 0.75,
    mode: "fast",
    num_images: 1,
    num_inference_steps: 20,
    guidance_scale: 6.5,
  });
  const [referenceFile, setReferenceFile] = useState(null);
  const [referenceImages, setReferenceImages] = useState([]);
  const [controlPreviewUrl, setControlPreviewUrl] = useState("");
  const [historyImages, setHistoryImages] = useState([]);

  async function loadHistory() {
    try {
      const response = await fetch(apiUrl("/generation-history"));
      if (!response.ok) return;
      const result = await response.json();
      setHistoryImages(withApiBase(result.images || []));
    } catch (_) {
      // Ignore history fetch errors to avoid blocking UX.
    }
  }

  async function pollTrainingJob(jobId) {
    let keepPolling = true;
    while (keepPolling) {
      try {
        const response = await fetch(apiUrl(`/training-jobs/${jobId}`));
        if (!response.ok) throw new Error(await response.text());
        const result = await response.json();
        setTrainingStatus(result.status);
        setTrainingProgress(result.progress || 0);
        setTrainingLogs(result.logs || "");
        if (["completed", "failed"].includes((result.status || "").toLowerCase())) {
          keepPolling = false;
        } else {
          await new Promise((resolve) => setTimeout(resolve, 2500));
        }
      } catch (error) {
        setTrainingStatus("failed");
        setTrainingLogs(String(error.message || error));
        keepPolling = false;
      }
    }
  }

  async function handleCreateCharacter(event) {
    event.preventDefault();
    setLoading(true);
    setMessage("");
    try {
      const response = await fetch(apiUrl("/create-character"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...createForm,
          selected_indices: [0, 1, 2, 3],
        }),
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const result = await response.json();
      const images = withApiBase(result.image_urls);
      setCharacterImages(images);
      setSelectedBestImages(images);
      setCreatedCharacterName(result.character_name);
      setTrainingJobId(result.training_job_id);
      setTrainingStatus("pending");
      setTrainingProgress(0);
      setTrainingLogs("");
      pollTrainingJob(result.training_job_id);
      setMessage(`Character created. Training job started: ${result.training_job_id}`);
    } catch (error) {
      setMessage(`Create character failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleGenerateWithCharacter(event) {
    event.preventDefault();
    setLoading(true);
    setMessage("");
    try {
      const payload = {
        prompt: generateForm.prompt,
        character_name: generateForm.character_name || null,
        negative_prompt: generateForm.negative_prompt || "",
        mode: generateForm.mode,
      };
      if (generateForm.mode === "custom") {
        payload.num_images = Math.min(2, Math.max(1, Number(generateForm.num_images || 1)));
        payload.num_inference_steps = Math.min(
          40,
          Math.max(10, Number(generateForm.num_inference_steps || 20))
        );
        payload.guidance_scale = Math.min(10, Math.max(1, Number(generateForm.guidance_scale || 6.5)));
      }
      const response = await fetch(apiUrl("/generate-with-character"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const result = await response.json();
      setPanelImages(withApiBase(result.image_urls));
      loadHistory();
      setMessage(
        result.character_name
          ? `Generated with character memory: ${result.character_name}`
          : "Generated without matched character."
      );
    } catch (error) {
      setMessage(`Generation failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleGenerateWithReference(event) {
    event.preventDefault();
    if (!referenceFile) {
      setMessage("Please upload a reference image.");
      return;
    }
    setLoading(true);
    setMessage("");
    try {
      const formData = new FormData();
      formData.append("prompt", referenceForm.prompt);
      formData.append("reference_image", referenceFile);
      formData.append("character_name", referenceForm.character_name);
      formData.append("negative_prompt", referenceForm.negative_prompt);
      formData.append("control_mode", referenceForm.control_mode);
      formData.append("strictness", String(referenceForm.strictness));
      formData.append("mode", referenceForm.mode);
      if (referenceForm.mode === "custom") {
        formData.append("num_images", String(Math.min(2, Math.max(1, Number(referenceForm.num_images || 1)))));
        formData.append(
          "num_inference_steps",
          String(Math.min(40, Math.max(10, Number(referenceForm.num_inference_steps || 20))))
        );
        formData.append(
          "guidance_scale",
          String(Math.min(10, Math.max(1, Number(referenceForm.guidance_scale || 6.5))))
        );
      }
      const response = await fetch(apiUrl("/generate-with-reference"), {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        throw new Error(await response.text());
      }
      const result = await response.json();
      setReferenceImages(withApiBase(result.image_urls));
      setControlPreviewUrl(`${API_BASE}${result.control_preview_url}`);
      loadHistory();
      setMessage(
        result.character_name
          ? `Reference generation done with ${result.character_name}`
          : "Reference generation done."
      );
    } catch (error) {
      setMessage(`Reference generation failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleMarkBestImages() {
    if (!createdCharacterName) {
      setMessage("Create or load a character first.");
      return;
    }
    if (!selectedBestImages.length) {
      setMessage("Select at least one best image.");
      return;
    }
    setLoading(true);
    try {
      const relativePaths = selectedBestImages.map((item) => {
        const marker = "/storage/";
        const idx = item.indexOf(marker);
        if (idx >= 0) return `storage/${item.slice(idx + marker.length)}`;
        return item;
      });
      const response = await fetch(apiUrl(`/characters/${encodeURIComponent(createdCharacterName)}/best-images`), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_paths: relativePaths }),
      });
      if (!response.ok) throw new Error(await response.text());
      const result = await response.json();
      setMessage(`Best images updated for ${result.character_name}`);
    } catch (error) {
      setMessage(`Updating best images failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  async function handleRetrainCharacter() {
    if (!createdCharacterName) {
      setMessage("Create or load a character first.");
      return;
    }
    setLoading(true);
    try {
      const response = await fetch(apiUrl(`/characters/${encodeURIComponent(createdCharacterName)}/retrain`), {
        method: "POST",
      });
      if (!response.ok) throw new Error(await response.text());
      const result = await response.json();
      setTrainingJobId(result.training_job_id);
      setTrainingStatus("pending");
      setTrainingProgress(0);
      setTrainingLogs("");
      pollTrainingJob(result.training_job_id);
      setMessage(`Retraining queued for ${result.character_name}`);
    } catch (error) {
      setMessage(`Retraining failed: ${error.message}`);
    } finally {
      setLoading(false);
    }
  }

  const busyText = useMemo(() => (loading ? "Processing..." : "Ready"), [loading]);
  const characterModeEstimate = useMemo(() => {
    if (generateForm.mode === "quality") return "🎨 ~30-90 seconds";
    if (generateForm.mode === "custom") return "⚙️ custom (depends on settings)";
    return "⚡ ~5-15 seconds";
  }, [generateForm.mode]);
  const referenceModeEstimate = useMemo(() => {
    if (referenceForm.mode === "quality") return "🎨 ~30-90 seconds";
    if (referenceForm.mode === "custom") return "⚙️ custom (depends on settings)";
    return "⚡ ~5-15 seconds";
  }, [referenceForm.mode]);

  useEffect(() => {
    loadHistory();
  }, []);

  return (
    <main className="container">
      <h1>Auto Manga Panel Creator</h1>
      <p className="status">{busyText}</p>
      {message && <p className="message">{message}</p>}

      <section className="section">
        <h2>1) Create Character</h2>
        <form onSubmit={handleCreateCharacter} className="form">
          <input
            placeholder="Character name (Tour)"
            value={createForm.character_name}
            onChange={(e) => setCreateForm((v) => ({ ...v, character_name: e.target.value }))}
            required
          />
          <textarea
            placeholder="Character prompt"
            value={createForm.prompt}
            onChange={(e) => setCreateForm((v) => ({ ...v, prompt: e.target.value }))}
            required
          />
          <input
            placeholder="Negative prompt (optional)"
            value={createForm.negative_prompt}
            onChange={(e) => setCreateForm((v) => ({ ...v, negative_prompt: e.target.value }))}
          />
          <button disabled={loading} type="submit">
            Create Character + Start LoRA
          </button>
        </form>
        {trainingJobId && <p>Training Job ID: {trainingJobId}</p>}
        {trainingStatus && (
          <>
            <p>Training Status: {trainingStatus}</p>
            <progress max="100" value={trainingProgress} style={{ width: "100%" }} />
            <p>Progress: {trainingProgress}%</p>
            {trainingLogs && <pre className="logs">{trainingLogs}</pre>}
          </>
        )}
      </section>

      <ImageGrid title="Character Variations" images={characterImages} />
      {characterImages.length > 0 && (
        <section className="section">
          <h3>Mark Best Character Images</h3>
          <div className="grid">
            {characterImages.map((src) => {
              const selected = selectedBestImages.includes(src);
              return (
                <label key={src} className={`selectable-card ${selected ? "selected" : ""}`}>
                  <img src={src} alt="character variation" className="image-card" />
                  <input
                    type="checkbox"
                    checked={selected}
                    onChange={(e) => {
                      setSelectedBestImages((prev) =>
                        e.target.checked ? [...prev, src] : prev.filter((item) => item !== src)
                      );
                    }}
                  />
                  <span>Best</span>
                </label>
              );
            })}
          </div>
          <button disabled={loading} type="button" onClick={handleMarkBestImages}>
            Save Best Images
          </button>
          <button disabled={loading} type="button" onClick={handleRetrainCharacter}>
            Retrain Using Best Images
          </button>
        </section>
      )}

      <section className="section">
        <h2>2) Generate with Character Memory</h2>
        <p>Estimated time: {characterModeEstimate}</p>
        <form onSubmit={handleGenerateWithCharacter} className="form">
          <textarea
            placeholder="Prompt (Tour is fighting an enemy)"
            value={generateForm.prompt}
            onChange={(e) => setGenerateForm((v) => ({ ...v, prompt: e.target.value }))}
            required
          />
          <input
            placeholder="Character name (optional, auto-detected if omitted)"
            value={generateForm.character_name}
            onChange={(e) => setGenerateForm((v) => ({ ...v, character_name: e.target.value }))}
          />
          <input
            placeholder="Negative prompt (optional)"
            value={generateForm.negative_prompt}
            onChange={(e) => setGenerateForm((v) => ({ ...v, negative_prompt: e.target.value }))}
          />
          <label className="label">
            Mode
            <select
              value={generateForm.mode}
              onChange={(e) =>
                setGenerateForm((v) => {
                  const nextMode = e.target.value;
                  if (nextMode === "fast") {
                    return { ...v, mode: nextMode, num_images: 1, num_inference_steps: 20, guidance_scale: 6.5 };
                  }
                  if (nextMode === "quality") {
                    return { ...v, mode: nextMode, num_images: 2, num_inference_steps: 35, guidance_scale: 7.5 };
                  }
                  return { ...v, mode: nextMode };
                })
              }
            >
              <option value="fast">Fast ⚡ (Recommended for testing)</option>
              <option value="quality">Quality 🎨 (High quality)</option>
              <option value="custom">Custom ⚙️</option>
            </select>
          </label>
          {generateForm.mode === "custom" && (
            <>
              <label className="label">
                Steps ({generateForm.num_inference_steps})
                <input
                  type="range"
                  min="10"
                  max="40"
                  step="1"
                  value={generateForm.num_inference_steps}
                  onChange={(e) =>
                    setGenerateForm((v) => ({ ...v, num_inference_steps: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="label">
                Images ({generateForm.num_images})
                <input
                  type="range"
                  min="1"
                  max="2"
                  step="1"
                  value={generateForm.num_images}
                  onChange={(e) => setGenerateForm((v) => ({ ...v, num_images: Number(e.target.value) }))}
                />
              </label>
              <label className="label">
                Guidance ({generateForm.guidance_scale})
                <input
                  type="range"
                  min="5"
                  max="9"
                  step="0.1"
                  value={generateForm.guidance_scale}
                  onChange={(e) => setGenerateForm((v) => ({ ...v, guidance_scale: Number(e.target.value) }))}
                />
              </label>
            </>
          )}
          <button disabled={loading} type="submit">
            Generate Panels
          </button>
        </form>
      </section>

      <ImageGrid title="Generated Panels" images={panelImages} />

      <section className="section">
        <h2>3) Generate with Reference + Text (ControlNet)</h2>
        <p>Estimated time: {referenceModeEstimate}</p>
        <form onSubmit={handleGenerateWithReference} className="form">
          <textarea
            placeholder="Use this image + generate manga panel where Tour is fighting enemy"
            value={referenceForm.prompt}
            onChange={(e) => setReferenceForm((v) => ({ ...v, prompt: e.target.value }))}
            required
          />
          <input
            placeholder="Character name (optional)"
            value={referenceForm.character_name}
            onChange={(e) => setReferenceForm((v) => ({ ...v, character_name: e.target.value }))}
          />
          <label className="label">
            Reference Image
            <input type="file" accept="image/*" onChange={(e) => setReferenceFile(e.target.files?.[0])} />
          </label>
          <label className="label">
            Control Mode
            <select
              value={referenceForm.control_mode}
              onChange={(e) => setReferenceForm((v) => ({ ...v, control_mode: e.target.value }))}
            >
              <option value="canny">Canny (edges)</option>
              <option value="openpose">OpenPose</option>
              <option value="depth">Depth</option>
            </select>
          </label>
          <label className="label">
            Strictness ({referenceForm.strictness})
            <input
              type="range"
              min="0.1"
              max="1"
              step="0.05"
              value={referenceForm.strictness}
              onChange={(e) => setReferenceForm((v) => ({ ...v, strictness: Number(e.target.value) }))}
            />
          </label>
          <label className="label">
            Mode
            <select
              value={referenceForm.mode}
              onChange={(e) =>
                setReferenceForm((v) => {
                  const nextMode = e.target.value;
                  if (nextMode === "fast") {
                    return { ...v, mode: nextMode, num_images: 1, num_inference_steps: 20, guidance_scale: 6.5 };
                  }
                  if (nextMode === "quality") {
                    return { ...v, mode: nextMode, num_images: 2, num_inference_steps: 35, guidance_scale: 7.5 };
                  }
                  return { ...v, mode: nextMode };
                })
              }
            >
              <option value="fast">Fast ⚡ (Recommended for testing)</option>
              <option value="quality">Quality 🎨 (High quality)</option>
              <option value="custom">Custom ⚙️</option>
            </select>
          </label>
          {referenceForm.mode === "custom" && (
            <>
              <label className="label">
                Steps ({referenceForm.num_inference_steps})
                <input
                  type="range"
                  min="10"
                  max="40"
                  step="1"
                  value={referenceForm.num_inference_steps}
                  onChange={(e) =>
                    setReferenceForm((v) => ({ ...v, num_inference_steps: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="label">
                Images ({referenceForm.num_images})
                <input
                  type="range"
                  min="1"
                  max="2"
                  step="1"
                  value={referenceForm.num_images}
                  onChange={(e) => setReferenceForm((v) => ({ ...v, num_images: Number(e.target.value) }))}
                />
              </label>
              <label className="label">
                Guidance ({referenceForm.guidance_scale})
                <input
                  type="range"
                  min="5"
                  max="9"
                  step="0.1"
                  value={referenceForm.guidance_scale}
                  onChange={(e) => setReferenceForm((v) => ({ ...v, guidance_scale: Number(e.target.value) }))}
                />
              </label>
            </>
          )}
          <button disabled={loading} type="submit">
            Generate with Reference
          </button>
        </form>
      </section>

      {controlPreviewUrl && (
        <section className="section">
          <h3>Control Preview</h3>
          <img src={controlPreviewUrl} alt="control preview" className="preview" />
        </section>
      )}
      <ImageGrid title="Reference-Conditioned Panels" images={referenceImages} />
      <ImageGrid title="Generation History" images={historyImages} />
    </main>
  );
}
