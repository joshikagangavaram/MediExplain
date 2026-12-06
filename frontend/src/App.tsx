import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import {
  Activity, ArrowDownRight, ArrowRight, BarChart3, CloudUpload, FileText,
  Check, ClipboardList, Database, HeartPulse, Info, LayoutDashboard, Menu,
  Microscope, ShieldCheck, Sparkles,
} from "lucide-react";

import { getApiHealth, getModelMetadata, requestExplanation, requestPrediction, type ApiHealth, type ExplanationMethod, type ExplanationResponse, type ModelMetadata, type PredictionPayload, type PredictionResponse } from "./services/api";

type PageId = "overview" | "prediction" | "explainability" | "insights" | "about";

const navigation: { id: PageId; label: string; icon: typeof Activity }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "prediction", label: "Risk Prediction", icon: HeartPulse },
  { id: "explainability", label: "Explainability", icon: Sparkles },
  { id: "insights", label: "Research Insights", icon: BarChart3 },
  { id: "about", label: "About", icon: Info },
];

const metrics = [
  { name: "Logistic Regression", accuracy: 0.885, precision: 0.839, recall: 0.929, f1: 0.881, auc: 0.966, color: "#7359cf" },
  { name: "Decision Tree", accuracy: 0.738, precision: 0.676, recall: 0.821, f1: 0.742, auc: 0.744, color: "#9b8adf" },
  { name: "Random Forest", accuracy: 0.852, precision: 0.806, recall: 0.893, f1: 0.847, auc: 0.943, color: "#b8aee8" },
];
const workflow = [
  { title: "Dataset", detail: "303 source records", icon: Database },
  { title: "Preprocessing", detail: "Train-only fitting", icon: ClipboardList },
  { title: "Model training", detail: "3 baseline models", icon: Activity },
  { title: "Prediction", detail: "Research workflow", icon: HeartPulse },
  { title: "Explainability", detail: "SHAP + LIME", icon: Sparkles },
];

function Sidebar({ active, onNavigate, open, onClose }: { active: PageId; onNavigate: (id: PageId) => void; open: boolean; onClose: () => void }) {
  return <>
    {open && <button className="sidebar-scrim" aria-label="Close navigation" onClick={onClose} />}
    <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
      <a className="brand" href="#overview" onClick={(event) => { event.preventDefault(); onNavigate("overview"); }}>
        <span className="brand-mark"><Activity size={21} strokeWidth={2.2} /></span>
        <span className="brand-copy"><strong>Medi<span>Explain</span></strong><small>RESEARCH STUDIO</small></span>
      </a>
      <div className="side-label">WORKSPACE</div>
      <nav id="primary-navigation" className="side-nav" aria-label="Main navigation">{navigation.map(({ id, label, icon: Icon }) =>
        <button key={id} className={`nav-item ${active === id ? "active" : ""}`} onClick={() => onNavigate(id)} aria-current={active === id ? "page" : undefined}>
          <Icon size={18} strokeWidth={1.8} /><span>{label}</span>{active === id && <span className="nav-active-dot" />}
        </button>)}</nav>
      <div className="sidebar-spacer" />
      <div className="prototype-card"><div className="prototype-icon"><ShieldCheck size={17} /></div><strong>Research prototype</strong><p>For learning and research. Not for medical decisions.</p><button onClick={() => onNavigate("about")}>About this project <ArrowRight size={13} /></button></div>
      <div className="sidebar-foot"><span className="status-dot" /> Version 1 <span className="foot-separator">·</span> Research prototype</div>
    </aside>
  </>;
}

function Header({ onMenu, active, menuOpen, menuButtonRef }: { onMenu: () => void; active: PageId; menuOpen: boolean; menuButtonRef: RefObject<HTMLButtonElement | null> }) {
  const label = navigation.find((item) => item.id === active)?.label ?? "Overview";
  return <header className="topbar"><div className="topbar-left"><button ref={menuButtonRef} className="mobile-menu icon-button" onClick={onMenu} aria-label={menuOpen ? "Close navigation" : "Open navigation"} aria-expanded={menuOpen} aria-controls="primary-navigation"><Menu size={20} /></button><div className="breadcrumb">Workspace <span>/</span> <strong>{label}</strong></div></div><div className="topbar-right"><div className="prototype-pill"><span className="status-dot" /> Research prototype</div><div className="avatar" aria-label="MediExplain research workspace">M</div></div></header>;
}

function PageContainer({ children, className = "" }: { children: ReactNode; className?: string }) { return <div className={`page-container ${className}`}>{children}</div>; }
function SectionHeading({ eyebrow, title, description, action }: { eyebrow?: string; title: string; description?: string; action?: ReactNode }) {
  return <div className="section-heading"><div>{eyebrow && <div className="eyebrow">{eyebrow}</div>}<h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>;
}
function StatCard({ label, value, detail, icon: Icon, tone }: { label: string; value: string; detail: string; icon: typeof Activity; tone: string }) {
  return <article className="stat-card"><div className={`stat-icon ${tone}`}><Icon size={18} strokeWidth={1.8} /></div><div className="stat-label">{label}</div><div className="stat-value">{value}</div><div className="stat-detail">{detail}</div></article>;
}
function EmptyState({ icon: Icon, title, description }: { icon: typeof Activity; title: string; description: string }) {
  return <div className="empty-state"><div className="empty-icon"><Icon size={22} strokeWidth={1.7} /></div><h3>{title}</h3><p>{description}</p></div>;
}
function WorkflowStep({ step, index, last }: { step: typeof workflow[number]; index: number; last: boolean }) {
  const Icon = step.icon;
  return <div className="workflow-step"><div className="step-icon-wrap"><div className={`step-icon ${index === 4 ? "step-final" : ""}`}><Icon size={18} strokeWidth={1.8} /></div>{!last && <div className="step-connector"><Check size={10} /></div>}</div><div><strong>{step.title}</strong><span>{step.detail}</span></div></div>;
}

function ChartCard() {
  const metricNames = ["Accuracy", "Precision", "Recall", "F1 score", "ROC–AUC"] as const;
  return <section className="panel chart-panel"><SectionHeading eyebrow="HELD-OUT TEST SET" title="Baseline model performance" description="Scores recorded on the 61-record test split. Higher is better." action={<div className="split-badge"><span className="mini-dot" /> 80:20 stratified split</div>} />
    <div className="chart-legend">{metrics.map((model) => <span key={model.name}><i style={{ background: model.color }} />{model.name}</span>)}</div>
    <div className="chart-area"><div className="axis-labels"><span>1.0</span><span>0.8</span><span>0.6</span><span>0.4</span><span>0.2</span><span>0.0</span></div><div className="plot-wrap"><div className="grid-lines"><i /><i /><i /><i /><i /><i /></div><div className="chart-columns">{metricNames.map((metricName) => <div className="chart-column" key={metricName}><div className="bar-stack">{metrics.map((model) => <div key={model.name} className="bar-track"><div className="bar" style={{ height: `${model[metricName === "F1 score" ? "f1" : metricName === "ROC–AUC" ? "auc" : metricName.toLowerCase() as "accuracy" | "precision" | "recall"] * 100}%`, background: model.color }} title={`${model.name}: ${model[metricName === "F1 score" ? "f1" : metricName === "ROC–AUC" ? "auc" : metricName.toLowerCase() as "accuracy" | "precision" | "recall"].toFixed(3)}`} /></div>)}</div><span className="chart-x-label">{metricName}</span></div>)}</div></div></div>
    <div className="chart-note"><Info size={14} /> Single holdout evaluation; results may not generalize to other populations or care settings.</div>
  </section>;
}

function PerformanceTable() {
  return <section className="panel table-panel"><div className="table-heading"><div><div className="eyebrow">AT A GLANCE</div><h3>Model metrics</h3></div><span className="table-tag">Positive class · 1</span></div><div className="table-scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC–AUC</th></tr></thead><tbody>{metrics.map((model, index) => <tr key={model.name}><td><span className="model-dot" style={{ background: model.color }} />{model.name}{index === 0 && <span className="best-tag">Top recall</span>}</td><td>{model.accuracy.toFixed(3)}</td><td>{model.precision.toFixed(3)}</td><td className="recall-cell">{model.recall.toFixed(3)}</td><td>{model.f1.toFixed(3)}</td><td>{model.auc.toFixed(3)}</td></tr>)}</tbody></table></div></section>;
}

function Overview({ onNavigate }: { onNavigate: (id: PageId) => void }) {
  return <PageContainer>
    <div className="welcome-row"><div className="welcome-copy"><div className="eyebrow"><span className="eyebrow-line" />MAKING AI HEALTHCARE PREDICTIONS UNDERSTANDABLE</div><h1>Making AI Healthcare<br className="desktop-break" /> Predictions <span>Understandable</span></h1><p>A research prototype exploring how machine learning and explainable AI can make healthcare risk predictions easier to understand.</p><div className="welcome-actions"><button className="primary-button" onClick={() => onNavigate("prediction")}>Explore risk prediction <ArrowRight size={16} /></button><button className="text-button" onClick={() => onNavigate("about")}>About the research <ArrowDownRight size={15} /></button></div></div><div className="hero-art" aria-hidden="true"><div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="art-center"><Activity size={42} strokeWidth={1.35} /></div><div className="art-float float-a"><HeartPulse size={17} /></div><div className="art-float float-b"><Sparkles size={16} /></div><div className="art-float float-c"><BarChart3 size={16} /></div><div className="art-caption">Human insight <span>+</span> Machine learning</div></div></div>
    <div className="stat-grid"><StatCard label="Dataset records" value="303" detail="UCI Heart Disease dataset" icon={Database} tone="lavender" /><StatCard label="Input features" value="13" detail="Processed model inputs" icon={ClipboardList} tone="blue" /><StatCard label="Baseline models" value="3" detail="Classifiers compared" icon={Activity} tone="peach" /><StatCard label="Explanation methods" value="02" detail="SHAP and LIME" icon={Sparkles} tone="mint" /></div>
    <div className="performance-grid"><ChartCard /><PerformanceTable /></div>
    <section className="workflow-panel"><SectionHeading eyebrow="FROM DATA TO UNDERSTANDING" title="A transparent research workflow" description="Each stage builds on the last, from the original public dataset to model explanations." action={<button className="subtle-link" onClick={() => onNavigate("insights")}>View research notes <ArrowRight size={14} /></button>} /><div className="workflow-steps">{workflow.map((step, index) => <WorkflowStep key={step.title} step={step} index={index} last={index === workflow.length - 1} />)}</div></section>
    <div className="disclaimer-strip"><ShieldCheck size={17} /><div><strong>An educational research prototype</strong><span>MediExplain is not clinically validated and should not be used for medical decisions.</span></div><button onClick={() => onNavigate("about")}>Learn more <ArrowRight size={14} /></button></div>
    <footer className="page-footer"><span>© 2026 MediExplain Research Studio</span><span>Built for clarity, curiosity & responsible research</span></footer>
  </PageContainer>;
}


type Key = "age"|"sex"|"cp"|"trestbps"|"chol"|"fbs"|"restecg"|"thalach"|"exang"|"oldpeak"|"slope"|"ca"|"thal";
type Values = Record<Key,string>;
const blank:Values={age:"",sex:"",cp:"",trestbps:"",chol:"",fbs:"",restecg:"",thalach:"",exang:"",oldpeak:"",slope:"",ca:"",thal:""};
const featureKeys = Object.keys(blank) as Key[];
function predictionsMatch(first: PredictionResponse | null | undefined, second: PredictionResponse): boolean {
  return !!first && first.predicted_class === second.predicted_class
    && first.model_identifier === second.model_identifier
    && first.class_meaning === second.class_meaning
    && Math.abs(first.class_0_probability - second.class_0_probability) <= 1e-8
    && Math.abs(first.class_1_probability - second.class_1_probability) <= 1e-8;
}
const choices:Partial<Record<Key,string[]>>={sex:["0 - Female","1 - Male"],cp:["1 - Typical angina","2 - Atypical angina","3 - Non-anginal pain","4 - Asymptomatic"],fbs:["0 - At most 120 mg/dl","1 - Above 120 mg/dl"],restecg:["0 - Normal","1 - ST-T abnormality","2 - Probable/definite LV hypertrophy"],exang:["0 - No","1 - Yes"],slope:["1 - Upsloping","2 - Flat","3 - Downsloping"],ca:["0","1","2","3","Unknown / null"],thal:["3 - Normal","6 - Fixed defect","7 - Reversible defect","Unknown / null"]};
const labels:Record<Key,string>={age:"Age",sex:"Sex",cp:"Chest pain type",trestbps:"Resting blood pressure",chol:"Cholesterol",fbs:"Fasting blood sugar",restecg:"Resting ECG",thalach:"Maximum heart rate",exang:"Exercise-induced angina",oldpeak:"Oldpeak",slope:"ST slope",ca:"Number of major vessels (ca)",thal:"Thalassemia result (thal)"};
const help:Record<Key,string>={age:"Years; observed range 29-77.",sex:"Dataset sex encoding.",cp:"Choose the recorded chest pain type.",trestbps:"mm Hg; observed range 94-200.",chol:"mg/dl; observed range 126-564.",fbs:"Fasting blood sugar relative to 120 mg/dl.",restecg:"Resting electrocardiogram category.",thalach:"Beats per minute; observed range 71-202.",exang:"Angina during exercise.",oldpeak:"ST depression; observed range 0-6.2.",slope:"Peak exercise ST segment slope.",ca:"Choose unknown if unavailable.",thal:"Choose unknown if unavailable."};
const groups:{title:string;keys:Key[]}[]=[{title:"A. Basic Information",keys:["age","sex"]},{title:"B. Clinical Measurements",keys:["trestbps","chol","thalach","oldpeak"]},{title:"C. Clinical Indicators",keys:["cp","fbs","restecg","exang","slope"]},{title:"D. Additional Features",keys:["ca","thal"]}];

function TestReportUpload({ file, onSelect }: { file: File | null; onSelect: (file: File | null) => void }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const choose = (candidate?: File) => {
    if (!candidate) return;
    const extension = candidate.name.split(".").pop()?.toLowerCase();
    const allowed = ["pdf", "jpg", "jpeg", "png"];
    const mime = candidate.type.toLowerCase();
    const expectedMime = extension === "pdf" ? "application/pdf" : extension === "png" ? "image/png" : "image/jpeg";
    const mimeOk = !mime || mime === "application/octet-stream" || mime === expectedMime;
    if (!extension || !allowed.includes(extension) || !mimeOk) {
      setError("Choose a PDF, JPG, JPEG or PNG file.");
      return;
    }
    if (candidate.size > 10 * 1024 * 1024) {
      setError("The selected file is larger than 10 MB. Choose a smaller file.");
      return;
    }
    setError("");
    onSelect(candidate);
  };
  const onInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    choose(event.currentTarget.files?.[0]);
    event.currentTarget.value = "";
  };
  const onDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    choose(event.dataTransfer.files[0]);
  };
  const sizeLabel = file ? file.size < 1024 * 1024
    ? `${(file.size / 1024).toFixed(0)} KB`
    : `${(file.size / (1024 * 1024)).toFixed(2)} MB` : "";
  return <section className="panel report-upload">
    <div className="report-upload-heading"><div><div className="eyebrow">OPTIONAL REFERENCE</div><h2>Upload Test Report</h2><p>Choose a report to keep alongside this form.</p></div><span className="report-upload-icon"><CloudUpload size={20}/></span></div>
    <div className={`report-dropzone ${dragging ? "is-dragging" : ""}`} onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={onDrop}>
      {file ? <div className="report-selected"><FileText size={20}/><div className="report-file-meta"><strong>{file.name}</strong><span>{sizeLabel}</span></div><button type="button" className="report-remove" onClick={() => { onSelect(null); setError(""); }}>Remove</button><button type="button" className="report-browse" onClick={() => inputRef.current?.click()}>Replace</button></div>
        : <><CloudUpload size={24}/><strong>Drag and drop your report here</strong><span>PDF, JPG, JPEG or PNG · up to 10 MB</span><button type="button" className="secondary-button" onClick={() => inputRef.current?.click()}>Choose file</button></>}
    </div>
    <input ref={inputRef} className="report-file-input" type="file" accept=".pdf,.jpg,.jpeg,.png,application/pdf,image/jpeg,image/png" onChange={onInputChange} aria-label="Choose a test report file"/>
    {error && <p className="report-error" role="alert">{error}</p>}
    <p className="report-privacy"><ShieldCheck size={14}/>Uploaded reports are for reference only. They stay in this page's local state, are not sent to a server or prediction API, and are not analyzed by the prediction model.</p>
  </section>;
}



function PredictionPage({ onInvalidate, onPrediction, onOpenExplainability }: {
  onInvalidate: () => void;
  onPrediction: (input: PredictionPayload, prediction: PredictionResponse) => void;
  onOpenExplainability: () => void;
}) {
  const [report, setReport] = useState<File | null>(null);
  const [uploadVersion, setUploadVersion] = useState(0);
  const [v, setV] = useState<Values>(blank);
  const [errors, setErrors] = useState<Partial<Record<Key, string>>>({});
  const [notice, setNotice] = useState("");
  const [done, setDone] = useState(false);
  const [health, setHealth] = useState<ApiHealth | null>(null);
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null);
  const [contextLoading, setContextLoading] = useState(true);
  const [contextError, setContextError] = useState("");
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState("");
  const predictionRequestId = useRef(0);
  const predictionInFlight = useRef(false);

  useEffect(() => {
    let current = true;
    Promise.allSettled([getApiHealth(), getModelMetadata()]).then(([healthResult, metadataResult]) => {
      if (!current) return;
      if (healthResult.status === "fulfilled") setHealth(healthResult.value);
      if (metadataResult.status === "fulfilled") setMetadata(metadataResult.value);
      const failures = [healthResult, metadataResult].filter((result): result is PromiseRejectedResult => result.status === "rejected");
      if (failures.length) setContextError("Some API status or model information could not be loaded.");
      setContextLoading(false);
    });
    return () => { current = false; };
  }, []);

  const update = (key: Key, value: string) => {
    predictionRequestId.current += 1;
    predictionInFlight.current = false;
    setPredictionLoading(false);
    onInvalidate();
    setV((state) => ({ ...state, [key]: value }));
    setErrors((state) => { const next = { ...state }; delete next[key]; return next; });
    setDone(false); setNotice(""); setPrediction(null); setPredictionError("");
  };

  const reset = () => {
    predictionRequestId.current += 1;
    predictionInFlight.current = false;
    setPredictionLoading(false);
    onInvalidate();
    setV(blank); setErrors({}); setNotice(""); setDone(false);
    setReport(null); setUploadVersion((value) => value + 1);
    setPrediction(null); setPredictionError("");
  };

  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (predictionInFlight.current) return;
    const nextErrors: Partial<Record<Key, string>> = {};
    (Object.keys(labels) as Key[]).forEach((key) => {
      const value = v[key];
      if (!value) nextErrors[key] = "Choose or enter a value.";
      else if (choices[key] && !choices[key]!.some((item) => (item === "Unknown / null" ? "null" : item.split(" - ")[0]) === value)) nextErrors[key] = "Choose a listed category.";
      else if (!choices[key] && (!Number.isFinite(Number(value)) || (key !== "oldpeak" && !Number.isInteger(Number(value))))) nextErrors[key] = key === "oldpeak" ? "Enter a finite number." : "Enter a finite whole number.";
    });
    setErrors(nextErrors); setDone(true);
    if (Object.keys(nextErrors).length) {
      setNotice("Review the highlighted fields before submitting.");
      setPrediction(null);
      return;
    }

    const payload: PredictionPayload = {
      age: Number(v.age),
      sex: Number(v.sex) as 0 | 1,
      cp: Number(v.cp) as 1 | 2 | 3 | 4,
      trestbps: Number(v.trestbps),
      chol: Number(v.chol),
      fbs: Number(v.fbs) as 0 | 1,
      restecg: Number(v.restecg) as 0 | 1 | 2,
      thalach: Number(v.thalach),
      exang: Number(v.exang) as 0 | 1,
      oldpeak: Number(v.oldpeak),
      slope: Number(v.slope) as 1 | 2 | 3,
      ca: v.ca === "null" ? null : Number(v.ca) as 0 | 1 | 2 | 3,
      thal: v.thal === "null" ? null : Number(v.thal) as 3 | 6 | 7,
    };

    onInvalidate();
    const requestId = ++predictionRequestId.current;
    predictionInFlight.current = true;
    setPrediction(null); setPredictionError(""); setPredictionLoading(true); setNotice("");
    try {
      const result = await requestPrediction(payload);
      if (predictionRequestId.current !== requestId) return;
      setPrediction(result);
      onPrediction(payload, result);
      setNotice("Prediction received from the research model.");
    } catch (error) {
      if (predictionRequestId.current === requestId) setPredictionError(error instanceof Error ? error.message : "The prediction request failed.");
    } finally {
      if (predictionRequestId.current === requestId) {
        predictionInFlight.current = false;
        setPredictionLoading(false);
      }
    }
  };

  const apiStatus = contextLoading ? "Checking API" : health?.model_loaded ? "Model ready" : health?.status === "degraded" ? "Model unavailable" : "API unavailable";
  const modelName = metadata?.model_identifier
    .replace(/\.joblib$/i, "").replace(/^(final_research_|final_)/i, "")
    .replace(/[_-]+/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());

  return <PageContainer className="prediction-page">
    <div className="subpage-intro prediction-intro"><div className="eyebrow"><span className="eyebrow-line"/>MODEL EXPLORER</div><h1>Risk Prediction</h1><p>Enter the 13 research features to request a prediction from the connected research model.</p></div>
    <div className="api-context panel" aria-live="polite"><span className={`api-status-dot ${health?.model_loaded ? "api-ready" : "api-waiting"}`}/><strong>{apiStatus}</strong><span>{metadata ? `Model: ${modelName}` : contextLoading ? "Loading model information..." : "Model information unavailable"}</span><span>{metadata ? `${metadata.expected_features.length} input features` : ""}</span>{contextError&&<span className="api-context-note">{contextError}</span>}</div>
    <div className="prediction-layout">
      <div className="prediction-left-column">
        <form className="panel prediction-form" onSubmit={submit} noValidate>
          <div className="prediction-form-heading"><div className="eyebrow">MODEL INPUT FEATURES<h2>Input details</h2></div><span>13 features</span></div>
          {groups.map((group)=><section className="prediction-section" key={group.title}><h3>{group.title}</h3><div className="prediction-fields">
            {group.keys.map((key)=><div className="prediction-field" key={key}><label htmlFor={"f-"+key}>{labels[key]}</label>
              {choices[key]?<select id={"f-"+key} value={v[key]} aria-invalid={!!errors[key]} aria-describedby={`help-${key}${errors[key] ? ` error-${key}` : ""}`} onChange={(event)=>update(key,event.currentTarget.value)}><option value="">Select an option</option>{choices[key]!.map((choice)=><option key={choice} value={choice==="Unknown / null"?"null":choice.split(" - ")[0]}>{choice}</option>)}</select>
                :<input id={"f-"+key} type="number" step={key==="oldpeak"?"any":"1"} value={v[key]} placeholder={help[key]} aria-invalid={!!errors[key]} aria-describedby={`help-${key}${errors[key] ? ` error-${key}` : ""}`} onChange={(event)=>update(key,event.currentTarget.value)}/>}
              <span id={`help-${key}`} className="prediction-helper">{help[key]} Guidance only, not a hard limit.</span>{errors[key]&&<span id={`error-${key}`} className="prediction-error" role="alert">{errors[key]}</span>}
            </div>)}
          </div></section>)}
          <div className="prediction-form-actions"><button className="secondary-button" type="button" onClick={reset}>Reset Form</button><button className="primary-button" type="submit" disabled={predictionLoading}>{predictionLoading?"Requesting prediction...":<>Get prediction <ArrowRight size={15}/></>}</button></div>
          {done&&notice&&<p className="form-notice" role="status">{notice}</p>}{predictionError&&<p className="prediction-api-error" role="alert">{predictionError}</p>}
        </form>
        <TestReportUpload key={uploadVersion} file={report} onSelect={setReport}/>
      </div>
      <aside className="panel result-panel">
        <div className="eyebrow">MODEL OUTPUT</div><h2>Prediction result</h2>
        {predictionLoading?<div className="result-state" role="status"><span className="loading-spinner"/>Requesting a prediction...</div>
          :predictionError?<div className="result-error" role="alert"><strong>Prediction unavailable</strong><span>{predictionError}</span></div>
          :prediction?<><div className="result-success" role="status"><span className="success-mark">✓</span>Prediction received</div>
            <div className="predicted-class"><span>Predicted class</span><strong>Class {prediction.predicted_class}</strong><p>{prediction.class_meaning}</p></div>
            <div className="probability-row"><div><span>Class 0 probability</span><strong>{(prediction.class_0_probability*100).toFixed(1)}%</strong></div><div className="probability-track"><span className="class-zero-bar" style={{width:`${prediction.class_0_probability*100}%`}}/></div></div>
            <div className="probability-row"><div><span>Class 1 probability</span><strong>{(prediction.class_1_probability*100).toFixed(1)}%</strong></div><div className="probability-track"><span className="class-one-bar" style={{width:`${prediction.class_1_probability*100}%`}}/></div></div>
            <div className="result-detail"><span>Model</span><strong>{prediction.model_identifier}</strong></div>
            <button className="explanation-action" type="button" onClick={onOpenExplainability}><Sparkles size={15}/>Explore this prediction's explanations</button>
          </>:<div className="result-empty"><Activity size={22}/><strong>No prediction yet</strong><span>Complete the form to request a model result.</span></div>}
        <div className="prediction-disclaimer"><ShieldCheck size={16}/><span>Class 1 is the dataset-derived positive group, not a medical diagnosis. This research-model output is not for care decisions.</span></div>
      </aside>
    </div>
  </PageContainer>;
}

function ExplainabilityPage({
  input, prediction, method, onMethodChange, explanation, loading, error, onExplain,
}: {
  input: PredictionPayload | null;
  prediction: PredictionResponse | null;
  method: ExplanationMethod;
  onMethodChange: (method: ExplanationMethod) => void;
  explanation: { input: PredictionPayload; response: ExplanationResponse } | null;
  loading: boolean;
  error: string;
  onExplain: () => void;
}) {
  const inputMatches = !!input && !!explanation && featureKeys.every((key) => explanation.input[key] === input[key]);
  const response = inputMatches && explanation?.response.requested_method === method ? explanation.response : null;
  const shapRows = response?.shap?.contributions ?? [];
  const maxShap = Math.max(0, ...shapRows.map((item) => Math.abs(item.value)));
  const limeRows = response?.lime?.contributions ?? [];
  return <PageContainer className="subpage-container explainability-page">
    <div className="subpage-intro"><div className="eyebrow"><span className="eyebrow-line"/>MODEL TRANSPARENCY</div><h1>Explainability</h1><p>Inspect local explanations for the latest successful prediction. These describe this model's behavior for one input.</p></div>
    <div className="explanation-scope"><Sparkles size={16}/><span><strong>Individual prediction explanations</strong> · Global feature importance is not provided by this API.</span></div>
    {!input || !prediction ? <section className="panel explanation-empty"><EmptyState icon={Microscope} title="No prediction to explain yet" description="Run a successful prediction first. Its exact 13 input values will be used for the explanation request."/></section> : <>
      <section className="panel explanation-controls">
        <div><div className="eyebrow">LATEST SUCCESSFUL PREDICTION</div><h2>Class {prediction.predicted_class}</h2><p>{prediction.class_meaning}</p><span className="explanation-model">Model: {prediction.model_identifier}</span></div>
        <div className="explanation-actions"><label htmlFor="explanation-method">Explanation method</label><select id="explanation-method" value={method} disabled={loading} onChange={(event) => onMethodChange(event.currentTarget.value as ExplanationMethod)}><option value="shap">SHAP</option><option value="lime">LIME</option><option value="both">SHAP + LIME</option></select><button className="primary-button" type="button" onClick={onExplain} disabled={loading}>{loading ? "Generating explanation..." : "Explain this prediction"}<ArrowRight size={15}/></button></div>
      </section>
      <details className="panel explanation-input-details"><summary>Exact input snapshot · 13 features</summary><div className="explanation-input-values">{Object.entries(input).map(([key, value])=><div key={key}><span>{labels[key as Key] ?? key}</span><strong>{value === null ? "Unknown / null" : String(value)}</strong></div>)}</div></details>
      {loading && <div className="panel explanation-state" role="status"><span className="loading-spinner"/>Generating local explanation for the saved prediction input...</div>}
      {error && <div className="panel explanation-error" role="alert"><strong>Explanation unavailable</strong><span>{error}</span><small>Your prediction remains available. You can try again later.</small></div>}
      {!loading && !error && !response && <section className="panel explanation-empty"><EmptyState icon={Sparkles} title="No explanation generated" description="Choose SHAP, LIME, or both, then request an explanation for this prediction."/></section>}
      {response && <>
        <div className="explanation-input-note">Explanation linked to the exact 13-feature input used for this prediction.</div>
        {response.shap && <section className="panel explanation-card">
          <div className="explanation-card-heading"><div><div className="eyebrow">LOCAL FEATURE ATTRIBUTIONS</div><h2>SHAP contributions</h2><p>Contributions are on the class-1 log-odds scale.</p></div><span className="explanation-kind">One prediction</span></div>
          <p className="explanation-direction">{response.shap.direction}</p>
          <div className="explanation-metrics"><div><span>Base value (class-1 log-odds)</span><strong>{response.shap.base_value.toFixed(3)}</strong></div><div><span>Model output (class-1 log-odds)</span><strong>{response.shap.model_output.toFixed(3)}</strong></div><div><span>Additivity error</span><strong>{response.shap.additivity_error.toExponential(2)}</strong></div></div>
          {shapRows.length ? <div className="contribution-list">{shapRows.map((item, index) => { const width = maxShap ? Math.abs(item.value) / maxShap * 50 : 0; return <div className="contribution-row" key={`${item.transformed_feature}-${index}`}><div className="contribution-label"><strong>{item.feature_name}</strong><span>{item.input_feature}</span></div><div className="contribution-track"><i className={item.value >= 0 ? "contribution-positive" : "contribution-negative"} style={{ width: `${width}%`, left: item.value >= 0 ? "50%" : `calc(50% - ${width}%)` }}/></div><strong className={item.value >= 0 ? "contribution-value positive-value" : "contribution-value negative-value"}>{item.value >= 0 ? "+" : ""}{item.value.toFixed(4)}</strong><span className="contribution-direction">{item.value >= 0 ? "Raises class-1 log-odds" : "Lowers class-1 log-odds"}</span></div>; })}</div> : <p className="explanation-no-rows">No SHAP contribution rows were returned.</p>}
        </section>}
        {response.lime && <section className="panel explanation-card">
          <div className="explanation-card-heading"><div><div className="eyebrow">LOCAL SURROGATE</div><h2>LIME conditions and weights</h2><p>LIME is an approximate local surrogate; its weights describe that approximation.</p></div><span className="explanation-kind">Class {response.lime.explained_class}</span></div>
          <p className="explanation-direction">{response.lime.weight_meaning}</p>
          <div className="explanation-metrics lime-metrics"><div><span>Surrogate prediction for class 1</span><strong>{response.lime.local_prediction.toFixed(3)}</strong></div><div><span>Local surrogate fit score</span><strong>{response.lime.local_model_score.toFixed(3)}</strong></div><div><span>Neighborhood samples</span><strong>{response.lime.samples_used.toLocaleString()}</strong></div><div><span>Fitted model class 0 probability</span><strong>{(response.lime.class_0_model_probability * 100).toFixed(1)}%</strong></div><div><span>Fitted model class 1 probability</span><strong>{(response.lime.class_1_model_probability * 100).toFixed(1)}%</strong></div></div>
          <p className="lime-note">{response.lime.local_prediction_note}</p>
          {limeRows.length ? <ol className="lime-list">{limeRows.map((item, index) => <li key={`${item.condition}-${index}`}><span className="lime-rank">{index + 1}</span><div className="lime-condition"><strong>{item.condition}</strong><span>{item.feature_name} · {item.input_feature}</span></div><strong className={item.weight >= 0 ? "lime-weight-positive" : "lime-weight-negative"}>{item.weight >= 0 ? "+" : ""}{item.weight.toFixed(4)}</strong><span className="lime-effect">{item.weight >= 0 ? "Supports class 1" : "Opposes class 1"}</span></li>)}</ol> : <p className="explanation-no-rows">No LIME conditions were returned.</p>}
        </section>}
        {!response.shap && !response.lime && <section className="panel explanation-empty"><EmptyState icon={Info} title="No explanation output returned" description="The API response did not include a SHAP or LIME result for the selected method."/></section>}
        <p className="explanation-disclaimer">{response.disclaimer} These are not medical explanations or treatment guidance.</p>
      </>}
    </>}
  </PageContainer>;
}

const baselineHoldout = [
  { model: "Logistic Regression", accuracy: .885, precision: .839, recall: .929, f1: .881, auc: .966, cm: "[[28, 5], [2, 26]]" },
  { model: "Decision Tree", accuracy: .738, precision: .676, recall: .821, f1: .742, auc: .744, cm: "[[22, 11], [5, 23]]" },
  { model: "Random Forest", accuracy: .852, precision: .806, recall: .893, f1: .847, auc: .943, cm: "[[27, 6], [3, 25]]" },
];
const baselineCv = [
  { model: "Logistic Regression", accuracy: ".847 ± .011", precision: ".877 ± .061", recall: ".783 ± .051", f1: ".825 ± .008", auc: ".902 ± .016" },
  { model: "Decision Tree", accuracy: ".698 ± .067", precision: ".678 ± .084", recall: ".684 ± .058", f1: ".677 ± .047", auc: ".697 ± .061" },
  { model: "Random Forest", accuracy: ".814 ± .030", precision: ".813 ± .029", recall: ".774 ± .092", f1: ".790 ± .046", auc: ".893 ± .037" },
];
const tunedCv = [
  { model: "Logistic Regression", parameters: "C=1.0; class weight=balanced", f1: ".837 ± .029", baselineF1: ".825 ± .008", auc: ".902 ± .017", baselineAuc: ".902 ± .016" },
  { model: "Decision Tree", parameters: "Depth=3; minimum leaf=5; class weight=balanced", f1: ".759 ± .065", baselineF1: ".677 ± .047", auc: ".842 ± .062", baselineAuc: ".697 ± .061" },
  { model: "Random Forest", parameters: "100 trees; no depth cap; minimum leaf=1", f1: ".795 ± .052", baselineF1: ".790 ± .046", auc: ".897 ± .033", baselineAuc: ".893 ± .037" },
];
const nestedCv = [
  { model: "Logistic Regression", accuracy: ".835 ± .016", precision: ".849 ± .054", recall: ".783 ± .040", f1: ".813 ± .014", auc: ".905 ± .015" },
  { model: "Decision Tree", accuracy: ".748 ± .047", precision: ".759 ± .048", recall: ".665 ± .148", f1: ".700 ± .088", auc: ".797 ± .062" },
  { model: "Random Forest", accuracy: ".806 ± .043", precision: ".812 ± .055", recall: ".755 ± .111", f1: ".778 ± .060", auc: ".893 ± .038" },
];
const fairnessRows = [
  { group: "Female (sex=0)", n: 77, positive: 18, negative: 59, predictedPositive: 13, accuracy: ".909", precision: ".923", recall: ".667", fpr: ".017", f1: ".774", rate: ".169" },
  { group: "Male (sex=1)", n: 165, positive: 93, negative: 72, predictedPositive: 87, accuracy: ".818", precision: ".862", recall: ".806", fpr: ".167", f1: ".833", rate: ".527" },
];
const shapStability = [
  { feature: "Major vessels on fluoroscopy: 0 vessels", mean: ".68360", sd: ".00744", rank: "1.00", top: "5/5" },
  { feature: "Chest pain type: Asymptomatic", mean: ".51367", sd: ".01205", rank: "2.00", top: "5/5" },
  { feature: "Thal test result: Reversible defect", mean: ".38312", sd: ".00811", rank: "3.00", top: "5/5" },
  { feature: "Sex: Female", mean: ".29540", sd: ".00530", rank: "4.80", top: "4/5" },
  { feature: "Maximum heart rate", mean: ".29470", sd: ".01061", rank: "5.20", top: "3/5" },
];

function SourceNote({ children }: { children: ReactNode }) { return <p className="research-source">Source: {children}</p>; }

function HoldoutAccuracyChart() {
  return <div className="holdout-chart" role="img" aria-label="Baseline holdout accuracy: Logistic Regression 88.5 percent, Decision Tree 73.8 percent, Random Forest 85.2 percent">
    <div className="holdout-chart-title">Accuracy on the reserved holdout</div>
    {baselineHoldout.map((row) => <div className="holdout-chart-row" key={row.model}><span>{row.model}</span><div className="holdout-chart-track"><i style={{ width: `${row.accuracy * 100}%` }} /></div><strong>{(row.accuracy * 100).toFixed(1)}%</strong></div>)}
    <p>Single split descriptive results; not external or clinical validation.</p>
  </div>;
}

function ResearchInsightsPage({ onNavigate }: { onNavigate: (id: PageId) => void }) {
  return <PageContainer className="subpage-container insights-page">
    <div className="subpage-intro"><div className="eyebrow"><span className="eyebrow-line"/>RESEARCH LIBRARY</div><h1>Research Insights</h1><p>Reported evaluation results and methods from the MediExplain research workflow. These are aggregate study findings, separate from individual prediction explanations.</p></div>
    <div className="research-callout"><Info size={17}/><span>All results are exploratory model evaluations on the UCI Cleveland heart disease dataset. They are not clinical performance claims.</span></div>
    <section className="panel research-section"><SectionHeading eyebrow="BASELINE COMPARISON" title="One held-out test split" description="Baseline classifiers evaluated on the reserved 61-record test set; positive class is 1."/><HoldoutAccuracyChart/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Confusion matrix</th></tr></thead><tbody>{baselineHoldout.map((row)=><tr key={row.model}><th scope="row">{row.model}</th><td>{row.accuracy.toFixed(3)}</td><td>{row.precision.toFixed(3)}</td><td>{row.recall.toFixed(3)}</td><td>{row.f1.toFixed(3)}</td><td>{row.auc.toFixed(3)}</td><td>{row.cm}</td></tr>)}</tbody></table></div><p className="research-interpretation">The Stage 5 baseline selection rule prioritized recall, then F1 and ROC-AUC as tie-breakers. Logistic Regression ranked highest under that rule on this split.</p><SourceNote>reports/model_training_summary.txt; README.md</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="TRAINING PARTITION ONLY" title="Five-fold cross-validation" description="Mean ± sample standard deviation across five folds within the 242-record training partition. This is not the final holdout result."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>{baselineCv.map((row)=><tr key={row.model}><th scope="row">{row.model}</th><td>{row.accuracy}</td><td>{row.precision}</td><td>{row.recall}</td><td>{row.f1}</td><td>{row.auc}</td></tr>)}</tbody></table></div><p className="research-interpretation">Each fold fitted a fresh preprocessing-and-model pipeline on its training rows. The original 61-record test partition remained reserved.</p><SourceNote>reports/cross_validation_summary.txt</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="TRAINING PARTITION ONLY" title="Hyperparameter tuning" description="Selected with five-fold CV F1; displayed means ± sample SD. Tuned CV scores use the same folds that selected each configuration."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Model</th><th>Selected settings</th><th>Tuned F1</th><th>Baseline F1</th><th>Tuned ROC-AUC</th><th>Baseline ROC-AUC</th></tr></thead><tbody>{tunedCv.map((row)=><tr key={row.model}><th scope="row">{row.model}</th><td>{row.parameters}</td><td>{row.f1}</td><td>{row.baselineF1}</td><td>{row.auc}</td><td>{row.baselineAuc}</td></tr>)}</tbody></table></div><p className="research-interpretation">Because selection and scoring used the same CV folds, these selected scores may be optimistic; they are not an unbiased final estimate.</p><SourceNote>reports/hyperparameter_tuning_summary.txt</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="NESTED CV · TRAINING PARTITION ONLY" title="Nested cross-validation" description="Five outer folds with five-fold inner selection, using only the 242 training records. Values are outer-fold mean ± sample SD."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody>{nestedCv.map((row)=><tr key={row.model}><th scope="row">{row.model}</th><td>{row.accuracy}</td><td>{row.precision}</td><td>{row.recall}</td><td>{row.f1}</td><td>{row.auc}</td></tr>)}</tbody></table></div><div className="research-inline-facts"><div><span>Selection rule</span><strong>Mean outer F1, then ROC-AUC, then recall</strong></div><div><span>Selected model family</span><strong>Logistic Regression</strong></div><div><span>Final training-only settings</span><strong>C=1.0; class weight=balanced</strong></div></div><SourceNote>reports/final_research_summary.txt; reports/nested_cv_results.csv</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="FINAL HOLDOUT · EVALUATED ONCE" title="Nested-CV-selected model" description="The 61-record holdout was opened once after all model and parameter choices were complete."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Evaluation</th><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr></thead><tbody><tr><th scope="row">Previously recorded baseline</th><td>Logistic Regression</td><td>.8852</td><td>.8387</td><td>.9286</td><td>.8814</td><td>.9665</td></tr><tr><th scope="row">Final nested-CV-selected model</th><td>Logistic Regression</td><td>.8689</td><td>.8125</td><td>.9286</td><td>.8667</td><td>.9665</td></tr></tbody></table></div><p className="research-interpretation">This is a descriptive comparison of two runs on the same split, not an independent test of model superiority. Nested CV is internal validation; the holdout is one final estimate for this split.</p><SourceNote>reports/final_test_evaluation.csv; reports/final_research_summary.txt</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="EXPLAINABILITY STABILITY" title="Repeated training-only SHAP analysis" description="Mean absolute SHAP importance on class-1 log-odds across five repetitions; one-hot indicators are listed separately."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Transformed feature</th><th>Mean importance</th><th>SD</th><th>Mean rank</th><th>Top five</th></tr></thead><tbody>{shapStability.map((row)=><tr key={row.feature}><th scope="row">{row.feature}</th><td>{row.mean}</td><td>{row.sd}</td><td>{row.rank}</td><td>{row.top}</td></tr>)}</tbody></table></div><div className="research-inline-facts"><div><span>Pairwise rank correlation</span><strong>.991 mean (SD .002)</strong></div><div><span>Top-five overlap</span><strong>4.20 / 5 mean; Jaccard .733</strong></div><div><span>Analysis scope</span><strong>242 training records; 5 folds × 5 repetitions</strong></div></div><p className="research-interpretation">Stability does not establish explanation correctness. Attributions depend on the fitted model and SHAP background; related one-hot features can share or redistribute attribution.</p><SourceNote>reports/explainability_stability_summary.txt</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="EXPLORATORY SUBGROUP ANALYSIS" title="Fairness analysis by recorded sex" description="Out-of-fold training-partition estimates from five stratified folds; class 1 is positive."/><div className="research-table-wrap"><table className="research-table"><thead><tr><th>Group</th><th>Records</th><th>Actual positive</th><th>Actual negative</th><th>Predicted positive</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>FPR</th><th>F1</th><th>Positive rate</th></tr></thead><tbody>{fairnessRows.map((row)=><tr key={row.group}><th scope="row">{row.group}</th><td>{row.n}</td><td>{row.positive}</td><td>{row.negative}</td><td>{row.predictedPositive}</td><td>{row.accuracy}</td><td>{row.precision}</td><td>{row.recall}</td><td>{row.fpr}</td><td>{row.f1}</td><td>{row.rate}</td></tr>)}</tbody></table></div><div className="research-inline-facts"><div><span>Absolute recall difference</span><strong>.140</strong></div><div><span>Absolute FPR difference</span><strong>.150</strong></div><div><span>Absolute positive-rate difference</span><strong>.358</strong></div></div><p className="research-interpretation">These results do not establish that the model is fair or unfair. Female positive support was 18 records, and precision used 13 predicted-positive records; subgroup estimates may be unstable. No confidence intervals or significance tests were estimated.</p><SourceNote>reports/fairness_analysis_summary.txt; reports/final_research_summary.txt</SourceNote></section>
    <section className="panel research-section"><SectionHeading eyebrow="METHODS AND LIMITATIONS" title="How to read these results"/><div className="research-method-grid"><div><h3>Dataset and target</h3><p>The project uses 303 records from the UCI Cleveland Heart Disease dataset. Original target values map as num=0 → class 0 and num=1–4 → class 1; the target is excluded from the 13 model inputs.</p></div><div><h3>Preprocessing</h3><p>Numeric features use training-fitted median imputation and scaling. Categorical features use training-fitted most-frequent imputation and one-hot encoding. The saved preprocessing pipeline is applied without fitting on evaluation rows.</p></div><div><h3>Model selection</h3><p>Baseline selection prioritized recall, then F1 and ROC-AUC. Nested CV later selected model family by outer-fold F1, then ROC-AUC and recall. Its final holdout evaluation is reported separately above.</p></div><div><h3>SHAP and LIME</h3><p>SHAP contributions describe the model's class-1 log-odds for transformed features. LIME fits a local surrogate and reports approximate, example-specific weights. Neither method establishes cause.</p></div><div><h3>Study limits</h3><p>This is a small historical dataset. Validation is internal to this dataset, with one reserved holdout; no external cohort or clinical validation was performed. Results may not generalize to other populations or care settings.</p></div><div><h3>Intended interpretation</h3><p>Scores and subgroup gaps are descriptive research findings, not clinical claims or fairness verdicts. MediExplain is not a diagnostic system and must not guide medical decisions.</p></div></div><SourceNote>reports/preprocessing_summary.txt; reports/final_research_summary.txt; reports/fairness_analysis_summary.txt; README.md</SourceNote><button className="primary-button research-action" type="button" onClick={() => onNavigate("prediction")}>Open Risk Prediction <ArrowRight size={15}/></button></section>
  </PageContainer>;
}

function AboutPage({ onNavigate }: { onNavigate: (id: PageId) => void }) {
  return <PageContainer className="subpage-container about-page">
    <div className="subpage-intro"><div className="eyebrow"><span className="eyebrow-line"/>ABOUT THE PROJECT</div><h1>Research with transparency at its core</h1><p>MediExplain explores how machine learning predictions can be made easier to inspect and understand.</p></div>
    <section className="panel about-research-card"><div className="about-research-icon"><Microscope size={22}/></div><div><div className="eyebrow">RESEARCH OBJECTIVE</div><h2>Make model behavior easier to examine</h2><p>The project builds a repeatable data-to-explanation workflow: prepare a public dataset, compare baseline classifiers, evaluate model behavior, and inspect local and global explanations.</p></div></section>
    <section className="panel about-section"><SectionHeading eyebrow="DATASET AND ATTRIBUTION" title="UCI Heart Disease, Cleveland data"/><p>The project uses the processed 303-record, 14-column dataset documented in the repository README (dataset ID 45). It maps the original target as num=0 to class 0 and num=1–4 to class 1, leaving 13 features as model inputs.</p><p className="dataset-attribution">Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). <em>Heart Disease</em> [Dataset]. UCI Machine Learning Repository. <a href="https://archive.ics.uci.edu/dataset/45/heart+disease" target="_blank" rel="noreferrer">Dataset record</a>. DOI: 10.24432/C52P4X. Licensed under CC BY 4.0.</p><SourceNote>README.md · Dataset source and attribution; reports/eda_summary.txt</SourceNote></section>
    <section className="panel about-section"><SectionHeading eyebrow="METHOD SUMMARY" title="A leakage-aware research workflow"/><ol className="about-method-list"><li><strong>Preprocess</strong><span>Fit median imputers and scaling for numeric fields, and most-frequent imputers and one-hot encoding for categorical fields, using training rows only.</span></li><li><strong>Compare</strong><span>Evaluate Logistic Regression, Decision Tree, and Random Forest baselines; prioritize recall for the baseline selection rule.</span></li><li><strong>Validate</strong><span>Use training-only cross-validation and nested cross-validation, then evaluate the selected pipeline once on the reserved holdout split.</span></li><li><strong>Explain</strong><span>Use SHAP class-1 log-odds attributions and LIME local-surrogate explanations to inspect model behavior, not causation.</span></li></ol><SourceNote>reports/preprocessing_summary.txt; reports/model_training_summary.txt; reports/final_research_summary.txt; README.md</SourceNote></section>
    <section className="about-use-callout"><ShieldCheck size={20}/><div><strong>For learning and research only</strong><p>This prototype is not clinically validated, is not a diagnostic system, and must not be used for diagnosis, treatment, or other medical decisions. Its findings may not generalize beyond this small historical dataset.</p></div></section>
    <button className="primary-button" type="button" onClick={() => onNavigate("insights")}>Explore research results <ArrowRight size={15}/></button>
  </PageContainer>;
}

function App() {
  const [activePage, setActivePage] = useState<PageId>("overview");
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const [latestInput, setLatestInput] = useState<PredictionPayload | null>(null);
  const [latestPrediction, setLatestPrediction] = useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<{ input: PredictionPayload; response: ExplanationResponse } | null>(null);
  const [explanationMethod, setExplanationMethod] = useState<ExplanationMethod>("both");
  const [explanationLoading, setExplanationLoading] = useState(false);
  const [explanationError, setExplanationError] = useState("");
  const explanationRequestId = useRef(0);

  useEffect(() => {
    if (!menuOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMenuOpen(false);
        menuButtonRef.current?.focus();
      }
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [menuOpen]);

  const invalidatePrediction = () => {
    explanationRequestId.current += 1;
    setLatestInput(null); setLatestPrediction(null); setExplanation(null);
    setExplanationError(""); setExplanationLoading(false);
  };
  const savePrediction = (input: PredictionPayload, prediction: PredictionResponse) => {
    setLatestInput(input); setLatestPrediction(prediction); setExplanation(null); setExplanationError("");
  };
  const runExplanation = async () => {
    if (!latestInput || !latestPrediction || explanationLoading) return;
    const inputSnapshot = latestInput;
    const predictionSnapshot = latestPrediction;
    const requestId = ++explanationRequestId.current;
    setExplanation(null); setExplanationError(""); setExplanationLoading(true);
    try {
      const response = await requestExplanation({ ...inputSnapshot, method: explanationMethod });
      if (explanationRequestId.current === requestId) {
        if (!response?.prediction || response.requested_method !== explanationMethod || !predictionsMatch(response.prediction, predictionSnapshot)) {
          throw new Error("The explanation response did not match the latest prediction. Run a new prediction before explaining it.");
        }
        setExplanation({ input: inputSnapshot, response });
      }
    } catch (error) {
      if (explanationRequestId.current === requestId) setExplanationError(error instanceof Error ? error.message : "The explanation request failed.");
    } finally {
      if (explanationRequestId.current === requestId) setExplanationLoading(false);
    }
  };
  const navigate = (id: PageId) => { setActivePage(id); setMenuOpen(false); window.scrollTo({ top: 0, behavior: "smooth" }); };
  return <div className="app-shell"><Sidebar active={activePage} onNavigate={navigate} open={menuOpen} onClose={() => setMenuOpen(false)} /><div className="main-shell"><Header onMenu={() => setMenuOpen((open) => !open)} active={activePage} menuOpen={menuOpen} menuButtonRef={menuButtonRef} /><main>{activePage === "overview" ? <Overview onNavigate={navigate} /> : activePage === "prediction" ? <PredictionPage onInvalidate={invalidatePrediction} onPrediction={savePrediction} onOpenExplainability={() => navigate("explainability")} /> : activePage === "explainability" ? <ExplainabilityPage input={latestInput} prediction={latestPrediction} method={explanationMethod} onMethodChange={(method) => { setExplanationMethod(method); setExplanation(null); setExplanationError(""); }} explanation={explanation} loading={explanationLoading} error={explanationError} onExplain={runExplanation} /> : activePage === "insights" ? <ResearchInsightsPage onNavigate={navigate} /> : activePage === "about" ? <AboutPage onNavigate={navigate} /> : null}</main></div></div>;
}

export default App;
