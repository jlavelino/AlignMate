/**
 * Local Pose Detection Service
 * Uses ONNX Runtime Web to run YOLOv8 pose models locally
 * Works offline in both web and mobile (Ionic Capacitor)
 */

import * as ort from "onnxruntime-web/wasm";
import {
  KEYPOINT_NAMES,
  evaluateMarchingGeometry,
  blendWithCosineTemplateScore,
  type PoseKeypoint,
  type MarchingTemporalSample,
  type MarchingTemporalSummary,
} from "./localDrills/templateGeometry";
import { scoreLocalAttention } from "./localDrills/localAttentionScorer";
import { scoreLocalSalutation } from "./localDrills/localSalutingScorer";
import { scoreLocalMarching } from "./localDrills/localMarchingScorer";

// Serve ONNX Runtime WASM binary locally from public/ort/ for full offline support.
// Passing only `{ wasm }` uses the bundled JS glue so Vite never tries to import `.mjs` from `/public`.
ort.env.wasm.wasmPaths = {
  wasm: "/ort/ort-wasm-simd-threaded.wasm",
};

export type { PoseKeypoint };

export interface PostureAnalysis {
  success: boolean;
  overall_score: number;
  raw_score: number;
  posture_status: string;
  feedback: string;
  confidence: number;
  keypoints: PoseKeypoint[];
  recommendations: string[];
  timestamp: string;
  model_used: string;
}

export interface ModelConfig {
  name: string;
  path: string;
  inputSize: number;
  confidence_threshold: number;
}

type PreprocessResult = {
  tensorData: Float32Array;
  scale: number;
  offsetX: number;
  offsetY: number;
  newWidth: number;
  newHeight: number;
};

class LocalPoseDetectionService {
  private session: ort.InferenceSession | null = null;
  private modelConfig: ModelConfig | null = null;
  private isLoading = false;
  private loadError: Error | null = null;
  private marchingTemporalSamples: MarchingTemporalSample[] = [];
  private marchingLastFrameAt = 0;
  private readonly MARCHING_WINDOW_MS = 1800;
  private readonly MARCHING_MAX_GAP_MS = 700;
  private readonly MARCHING_MIN_STEP_INTERVAL_MS = 180;
  private readonly MARCHING_MAX_STEP_INTERVAL_MS = 1100;

  /**
   * Available local ONNX pose model
   */
  private availableModels: ModelConfig[] = [
    {
      name: "yolov8n-pose",
      path: "/models/yolov8n-pose.onnx",
      inputSize: 640,
      confidence_threshold: 0.45,
    },
  ];

  /**
   * Load local ONNX model
   */
  async loadModel(_preferredModel: "nano" = "nano"): Promise<void> {
    void _preferredModel;
    if (this.session) {
      console.log("✅ Model already loaded:", this.modelConfig?.name);
      return;
    }

    if (this.isLoading) {
      console.log("⏳ Model loading in progress...");
      return;
    }

    this.isLoading = true;
    this.loadError = null;

    try {
      const config = this.availableModels[0];

      console.log(`🔄 Loading local pose model: ${config.name}...`);

      const session = await ort.InferenceSession.create(config.path, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      this.session = session;
      this.modelConfig = config;

      console.log(`✅ Model loaded successfully: ${config.name}`);
      console.log(`📊 Model info:`, {
        inputNames: session.inputNames,
        outputNames: session.outputNames,
        inputSize: config.inputSize,
      });
    } catch (error) {
      this.loadError = error as Error;
      console.error("❌ Failed to load pose model:", error);
      throw new Error(`Failed to load pose detection model: ${error}`);
    } finally {
      this.isLoading = false;
    }
  }

  /**
   * Check if model is ready
   */
  isModelReady(): boolean {
    return this.session !== null;
  }

  /**
   * Get model status
   */
  getModelStatus(): {
    loaded: boolean;
    loading: boolean;
    error: string | null;
    model: string | null;
  } {
    return {
      loaded: this.session !== null,
      loading: this.isLoading,
      error: this.loadError?.message || null,
      model: this.modelConfig?.name || null,
    };
  }

  /**
   * Preprocess image for YOLO model
   */
  private preprocessImage(
    imageData: ImageData,
    inputSize: number,
  ): PreprocessResult {
    const { width, height } = imageData;

    const scale = Math.min(inputSize / width, inputSize / height);
    const newWidth = Math.round(width * scale);
    const newHeight = Math.round(height * scale);

    const canvas = document.createElement("canvas");
    canvas.width = inputSize;
    canvas.height = inputSize;
    const ctx = canvas.getContext("2d")!;

    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, inputSize, inputSize);

    const offsetX = (inputSize - newWidth) / 2;
    const offsetY = (inputSize - newHeight) / 2;

    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = width;
    tempCanvas.height = height;
    const tempCtx = tempCanvas.getContext("2d")!;
    tempCtx.putImageData(imageData, 0, 0);

    ctx.drawImage(tempCanvas, offsetX, offsetY, newWidth, newHeight);

    const resizedData = ctx.getImageData(0, 0, inputSize, inputSize);
    const float32Data = new Float32Array(3 * inputSize * inputSize);

    for (let i = 0; i < resizedData.data.length; i += 4) {
      const pixelIndex = i / 4;
      const y = Math.floor(pixelIndex / inputSize);
      const x = pixelIndex % inputSize;

      float32Data[y * inputSize + x] = resizedData.data[i] / 255.0;
      float32Data[inputSize * inputSize + y * inputSize + x] =
        resizedData.data[i + 1] / 255.0;
      float32Data[2 * inputSize * inputSize + y * inputSize + x] =
        resizedData.data[i + 2] / 255.0;
    }

    return {
      tensorData: float32Data,
      scale,
      offsetX,
      offsetY,
      newWidth,
      newHeight,
    };
  }

  /**
   * Run pose detection on image
   */
  async detectPose(imageData: ImageData): Promise<PoseKeypoint[]> {
    if (!this.session || !this.modelConfig) {
      throw new Error("Model not loaded. Call loadModel() first.");
    }

    const { inputSize, confidence_threshold } = this.modelConfig;
    const preprocessed = this.preprocessImage(imageData, inputSize);

    const tensor = new ort.Tensor("float32", preprocessed.tensorData, [
      1,
      3,
      inputSize,
      inputSize,
    ]);

    const feeds: Record<string, ort.Tensor> = {};
    feeds[this.session.inputNames[0]] = tensor;

    const results = await this.session.run(feeds);
    const output = results[this.session.outputNames[0]];

    const outputData = output.data as Float32Array;
    const numBoxes = output.dims[2] || 0;

    let maxConf = 0;
    let bestBoxIndex = -1;

    for (let i = 0; i < numBoxes; i++) {
      const conf = outputData[4 * numBoxes + i];
      if (conf > maxConf && conf > confidence_threshold) {
        maxConf = conf;
        bestBoxIndex = i;
      }
    }

    const keypoints: PoseKeypoint[] = [];

    if (bestBoxIndex >= 0) {
      const keypointOffset = 5;

      for (let k = 0; k < 17; k++) {
        const baseIdx = (keypointOffset + k * 3) * numBoxes + bestBoxIndex;

        const x = outputData[baseIdx];
        const y = outputData[baseIdx + numBoxes];
        const conf = outputData[baseIdx + 2 * numBoxes];

        const unpaddedX = (x - preprocessed.offsetX) / preprocessed.newWidth;
        const unpaddedY = (y - preprocessed.offsetY) / preprocessed.newHeight;

        keypoints.push({
          x: this.clampUnit(unpaddedX),
          y: this.clampUnit(unpaddedY),
          confidence: conf,
          name: KEYPOINT_NAMES[k],
        });
      }
    }

    return keypoints;
  }

  /**
   * Analyze posture from base64 image
   */
  async analyzePosture(
    base64Image: string,
    postureType: "salutation" | "marching" | "attention" = "salutation",
  ): Promise<PostureAnalysis> {
    try {
      if (postureType !== "marching") {
        this.resetMarchingTemporalState();
      }

      if (!this.session) {
        await this.loadModel("nano");
      }

      const imageData = await this.base64ToImageData(base64Image);
      const keypoints = await this.detectPose(imageData);
      const analysis = this.analyzePoseKeypoints(keypoints, postureType);

      return {
        ...analysis,
        keypoints,
        timestamp: new Date().toISOString(),
        model_used: this.modelConfig?.name || "unknown",
      };
    } catch (error) {
      console.error("Error in analyzePosture:", error);
      return this.getFallbackAnalysis();
    }
  }

  private resetMarchingTemporalState(): void {
    this.marchingTemporalSamples = [];
    this.marchingLastFrameAt = 0;
  }

  private clampUnit(value: number): number {
    return Math.max(0, Math.min(1, value));
  }

  private buildMarchingTemporalSample(
    keypoints: PoseKeypoint[],
    timestamp: number,
  ): MarchingTemporalSample {
    const geometry = evaluateMarchingGeometry(keypoints, 0.35);

    if (!geometry.hasRequiredKeypoints) {
      return {
        timestamp,
        phase: "none",
        liftQuality: 0,
      };
    }

    return {
      timestamp,
      phase: geometry.phase,
      liftQuality: geometry.liftQuality,
    };
  }

  private updateMarchingTemporalSummary(
    sample: MarchingTemporalSample,
  ): MarchingTemporalSummary {
    if (
      this.marchingLastFrameAt > 0 &&
      sample.timestamp - this.marchingLastFrameAt > this.MARCHING_MAX_GAP_MS
    ) {
      this.resetMarchingTemporalState();
    }

    this.marchingLastFrameAt = sample.timestamp;
    this.marchingTemporalSamples.push(sample);
    this.marchingTemporalSamples = this.marchingTemporalSamples.filter(
      (item) => sample.timestamp - item.timestamp <= this.MARCHING_WINDOW_MS,
    );

    const samples = this.marchingTemporalSamples;
    const durationMs =
      samples.length > 1
        ? samples[samples.length - 1].timestamp - samples[0].timestamp
        : 0;
    const active = samples.filter((item) => item.phase !== "none");

    if (active.length < 3 || durationMs < 900) {
      return {
        hasEnoughData: false,
        durationMs,
        alternationScore: 0,
        liftScore: 0,
        cadenceScore: 0,
        temporalScore: 0,
      };
    }

    let observedChanges = 0;
    let validAlternations = 0;
    const transitionIntervals: number[] = [];

    let prevPhase = active[0].phase;
    let prevTimestamp = active[0].timestamp;

    for (let i = 1; i < active.length; i++) {
      const current = active[i];
      if (current.phase !== prevPhase) {
        observedChanges += 1;
        const interval = current.timestamp - prevTimestamp;

        if (
          interval >= this.MARCHING_MIN_STEP_INTERVAL_MS &&
          interval <= this.MARCHING_MAX_STEP_INTERVAL_MS
        ) {
          validAlternations += 1;
          transitionIntervals.push(interval);
          prevPhase = current.phase;
          prevTimestamp = current.timestamp;
        } else if (interval > this.MARCHING_MAX_STEP_INTERVAL_MS) {
          prevPhase = current.phase;
          prevTimestamp = current.timestamp;
        }
      }
    }

    const alternationScore =
      observedChanges > 0 ? validAlternations / observedChanges : 0;
    const liftScore =
      active.reduce((sum, item) => sum + item.liftQuality, 0) / active.length;

    const cadenceScore = (() => {
      if (transitionIntervals.length === 0) return 0.2;
      const targetInterval = 550;

      if (transitionIntervals.length === 1) {
        const deviation = Math.abs(transitionIntervals[0] - targetInterval);
        return this.clampUnit(1 - deviation / 350);
      }

      const mean =
        transitionIntervals.reduce((sum, value) => sum + value, 0) /
        transitionIntervals.length;
      const variance =
        transitionIntervals.reduce(
          (sum, value) => sum + (value - mean) * (value - mean),
          0,
        ) / transitionIntervals.length;
      const std = Math.sqrt(variance);
      const cv = mean > 0 ? std / mean : 1;

      const consistencyScore = this.clampUnit(1 - cv / 0.45);
      const tempoScore = this.clampUnit(
        1 - Math.abs(mean - targetInterval) / 350,
      );
      return consistencyScore * 0.6 + tempoScore * 0.4;
    })();

    const temporalScore = Math.round(
      (alternationScore * 0.4 + liftScore * 0.4 + cadenceScore * 0.2) * 100,
    );

    return {
      hasEnoughData: true,
      durationMs,
      alternationScore,
      liftScore,
      cadenceScore,
      temporalScore,
    };
  }

  /**
   * Convert base64 image to ImageData
   */
  private async base64ToImageData(base64: string): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext("2d")!;
        ctx.drawImage(img, 0, 0);
        resolve(ctx.getImageData(0, 0, img.width, img.height));
      };
      img.onerror = reject;
      img.src = base64;
    });
  }

  /**
   * Analyze pose keypoints using modular drill scorers and template alignment
   */
  private analyzePoseKeypoints(
    keypoints: PoseKeypoint[],
    postureType: "salutation" | "marching" | "attention",
  ): Omit<PostureAnalysis, "keypoints" | "timestamp" | "model_used"> {
    if (keypoints.length === 0) {
      return this.getFallbackAnalysis();
    }

    const visibleKeypoints = keypoints.filter((kp) => kp.confidence > 0.3);
    const avgConfidence =
      visibleKeypoints.length > 0
        ? visibleKeypoints.reduce((sum, kp) => sum + kp.confidence, 0) /
          visibleKeypoints.length
        : 0;

    if (visibleKeypoints.length < 5 || avgConfidence < 0.3) {
      return this.getFallbackAnalysis();
    }

    const faceNames = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"];
    const facePoints = keypoints.filter(
      (kp) => faceNames.includes(kp.name) && kp.confidence > 0.25,
    );
    const headPoint: PoseKeypoint | undefined =
      facePoints.length > 0
        ? {
            x:
              facePoints.reduce((sum, point) => sum + point.x, 0) /
              facePoints.length,
            y:
              facePoints.reduce((sum, point) => sum + point.y, 0) /
              facePoints.length,
            confidence:
              facePoints.reduce((sum, point) => sum + point.confidence, 0) /
              facePoints.length,
            name: "head",
          }
        : undefined;

    let score = 0;
    let scoreCap = 100;
    let feedback: string[] = [];
    let recommendations: string[] = [];
    let perfectCriticalChecksPassed = false;
    let marchingLegLiftDetectedInFrame = false;
    let marchingPassQualified = false;
    let marchingFormSignalCount = 0;

    if (postureType === "attention") {
      const res = scoreLocalAttention(
        keypoints,
        headPoint,
        visibleKeypoints,
        avgConfidence,
      );
      score = res.score;
      scoreCap = res.scoreCap;
      feedback = res.feedback;
      recommendations = res.recommendations;
      perfectCriticalChecksPassed = res.perfectCriticalChecksPassed;
    } else if (postureType === "salutation") {
      const res = scoreLocalSalutation(
        keypoints,
        headPoint,
        visibleKeypoints,
        avgConfidence,
      );
      score = res.score;
      scoreCap = res.scoreCap;
      feedback = res.feedback;
      recommendations = res.recommendations;
      perfectCriticalChecksPassed = res.perfectCriticalChecksPassed;
    } else {
      const geometry = evaluateMarchingGeometry(keypoints, 0.35);
      const res = scoreLocalMarching(
        keypoints,
        headPoint,
        visibleKeypoints,
        avgConfidence,
        geometry,
      );
      score = res.score;
      scoreCap = res.scoreCap;
      feedback = res.feedback;
      recommendations = res.recommendations;
      perfectCriticalChecksPassed = res.perfectCriticalChecksPassed;
      marchingLegLiftDetectedInFrame = res.marchingLegLiftDetectedInFrame;
      marchingPassQualified = res.marchingPassQualified;
      marchingFormSignalCount = res.marchingFormSignalCount;
    }

    let confidenceMultiplier = 1.0;
    if (avgConfidence < 0.45) {
      confidenceMultiplier = Math.max(0.45, avgConfidence / 0.45);
    } else if (avgConfidence < 0.65) {
      confidenceMultiplier = 0.92 + (avgConfidence - 0.45) * 0.35;
    }

    score = Math.round(score * confidenceMultiplier);

    const blended = blendWithCosineTemplateScore(
      keypoints,
      postureType,
      score,
      avgConfidence,
    );
    score = blended.score;

    if (blended.cosineScore !== null) {
      if (blended.cosineScore >= 80) {
        feedback.push("✓ Strong template alignment");
      } else if (blended.cosineScore < 60) {
        recommendations.push(
          `Improve ${postureType} shape alignment with the reference template`,
        );
      }
    }

    if (postureType === "marching") {
      const temporalSummary = this.updateMarchingTemporalSummary(
        this.buildMarchingTemporalSample(keypoints, Date.now()),
      );

      if (temporalSummary.hasEnoughData) {
        const temporalWeight =
          avgConfidence >= 0.7 ? 0.5 : avgConfidence >= 0.55 ? 0.4 : 0.28;
        score = Math.round(
          score * (1 - temporalWeight) +
            temporalSummary.temporalScore * temporalWeight,
        );

        if (
          temporalSummary.alternationScore >= 0.55 &&
          temporalSummary.liftScore >= 0.42
        ) {
          marchingPassQualified = true;
        }

        if (
          !marchingLegLiftDetectedInFrame &&
          temporalSummary.alternationScore >= 0.64 &&
          temporalSummary.liftScore >= 0.48
        ) {
          scoreCap = Math.max(scoreCap, 90);
        }

        if (temporalSummary.temporalScore >= 80) {
          feedback.push("✓ Cadence and step alternation are consistent");
        } else if (temporalSummary.temporalScore < 55) {
          recommendations.push(
            "Keep a steadier left-right cadence with clearer alternating steps",
          );
        }
      }
    }

    score = Math.min(score, scoreCap);
    score = Math.min(100, Math.max(0, score));

    if (
      postureType === "marching" &&
      marchingPassQualified &&
      marchingFormSignalCount >= 1 &&
      score < 75
    ) {
      score = 75;
      feedback.push("✓ Marching knee-lift motion detected");
    }

    const rawScore = score;
    const qualifiesForPerfect100 =
      perfectCriticalChecksPassed &&
      visibleKeypoints.length >= 15 &&
      avgConfidence >= 0.8;
    const displayScore = qualifiesForPerfect100 ? 100 : rawScore;

    const success = displayScore >= 75;
    const feedbackMessage =
      feedback.length > 0
        ? feedback.join(", ")
        : `${postureType.toUpperCase()}: ${displayScore}% - ${visibleKeypoints.length}/17 keypoints detected`;

    return {
      success,
      overall_score: displayScore,
      raw_score: rawScore,
      posture_status: this.getPostureStatus(displayScore),
      feedback: feedbackMessage,
      confidence: avgConfidence,
      recommendations:
        recommendations.length > 0
          ? recommendations
          : ["Maintain current posture"],
    };
  }

  private getPostureStatus(score: number): string {
    if (score >= 85) return "Outstanding";
    if (score >= 75) return "Excellent";
    if (score >= 65) return "Good";
    if (score >= 50) return "Fair";
    if (score >= 30) return "Needs Improvement";
    return "Poor Posture";
  }

  private getFallbackAnalysis(): PostureAnalysis {
    return {
      success: false,
      overall_score: 0,
      raw_score: 0,
      posture_status: "No Person Detected",
      feedback: "No person detected in frame",
      confidence: 0,
      keypoints: [],
      recommendations: [
        "Position yourself in front of camera",
        "Ensure full body is visible",
        "Check camera permissions and lighting",
      ],
      timestamp: new Date().toISOString(),
      model_used: "none",
    };
  }

  async unloadModel(): Promise<void> {
    if (this.session) {
      await this.session.release();
      this.session = null;
      this.modelConfig = null;
      console.log("✅ Model unloaded");
    }
  }
}

export const localPoseDetection = new LocalPoseDetectionService();
export { LocalPoseDetectionService };
