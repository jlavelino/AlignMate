import { useState, useRef, useEffect, type TouchEvent } from "react";
import supabase from "../supabase";
import { useLoading } from "../contexts/LoadingContext";
import { useAudio } from "../contexts/AudioContext";
import toast from "react-hot-toast";
import { hybridPostureService } from "../services/hybridPostureService";
import { useScanHistory } from "../hooks/useScanHistory";
import {
  IDEAL_KEYPOINTS,
  IDEAL_MARCHING_VARIANTS,
} from "../config/idealKeypoints";
import { mapMoveNetToCustom } from "../utils/keypointUtils";
import {
  drawIdealPoseGuide as renderIdealPoseGuide,
  drawSkeleton,
} from "../utils/skeletonRenderer";
import { evaluateAttention } from "../drills/attentionDrill";
import { evaluateSalutation } from "../drills/salutingDrill";
import { evaluateMarching } from "../drills/marchingDrill";
import type {
  BodyPartCorrection,
  CustomKeypoint,
  IdealPoint,
  PostureScoreResult,
  RawMoveNetKeypoint,
} from "../drills/types";
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-converter";
import "@tensorflow/tfjs-backend-cpu";
import "@tensorflow/tfjs-backend-webgl";
import * as poseDetection from "@tensorflow-models/pose-detection";
import salutingPreviewImg from "../../drill_preview/Saluting.jpg";
import attentionPreviewImg from "../../drill_preview/Postion of Attention.PNG";
import leftMarchingPreviewImg from "../../drill_preview/Left Marching.PNG";
import rightMarchingPreviewImg from "../../drill_preview/Right Marching.PNG";

interface PostureType {
  title: string;
  instructions: string;
  checkpoints: string[];
}

interface ScanResult {
  success: boolean;
  score: number;
  feedback: string;
  posture?: string;
  confidence?: number;
  recommendations?: string[];
  timestamp?: string;
  image?: string;
}

interface CameraError {
  title: string;
  message: string;
  action: string;
}

interface PostureTypes {
  [key: string]: PostureType;
}

export default function Camera() {
  const detectorRef = useRef<poseDetection.PoseDetector | null>(null);
  const tfBackendRef = useRef<string>("webgl");
  const detectorModelTypeRef = useRef<string | null>(null);
  const detectionErrorCountRef = useRef<number>(0);
  const detectorFallbackInProgressRef = useRef<boolean>(false);
  // --- 1. DEFINE MOVENET LOADER ---
  const loadMoveNet = async (forceLightning = false) => {
    try {
      // Prefer WebGL, then gracefully fall back to CPU for mobile/browser compatibility.
      const backendCandidates = ["webgl", "cpu"] as const;
      let backendReady = false;
      let activeBackend = tf.getBackend();
      for (const backend of backendCandidates) {
        try {
          if (tf.getBackend() !== backend) {
            await tf.setBackend(backend);
          }
          await tf.ready();
          activeBackend = tf.getBackend();
          if (activeBackend === backend) {
            backendReady = true;
            break;
          }
        } catch (backendError) {
          console.warn(
            `⚠️ Failed to initialize TF backend: ${backend}`,
            backendError,
          );
        }
      }

      if (!backendReady) {
        throw new Error("No TensorFlow backend could be initialized");
      }
      tfBackendRef.current = activeBackend;

      // Create the detector — try Thunder first for better limb accuracy,
      // but verify it with a warm-up inference and fall back to Lightning
      // if the device's GPU can't run it.
      const model = poseDetection.SupportedModels.MoveNet;
      const modelCandidates = forceLightning
        ? [poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING]
        : [
            poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
            poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING,
          ];

      if (detectorRef.current) {
        try {
          detectorRef.current.dispose();
        } catch {
          // ignore dispose errors
        }
        detectorRef.current = null;
      }

      let detectorLoaded = false;
      let lastDetectorError: unknown;

      for (const modelType of modelCandidates) {
        let candidate: poseDetection.PoseDetector | null = null;
        try {
          candidate = await poseDetection.createDetector(model, {
            modelType,
            enableSmoothing: true,
          });

          // Warm-up inference: surfaces GPU/shader failures before going live.
          const warmupCanvas = document.createElement("canvas");
          warmupCanvas.width = 256;
          warmupCanvas.height = 256;
          await candidate.estimatePoses(warmupCanvas);

          detectorRef.current = candidate;
          detectorModelTypeRef.current = modelType;
          detectionErrorCountRef.current = 0;
          detectorLoaded = true;
          console.log(
            `✅ MoveNet loaded (${modelType}) on backend: ${tfBackendRef.current}`,
          );
          break;
        } catch (modelError) {
          lastDetectorError = modelError;
          console.warn(`⚠️ MoveNet model failed: ${modelType}`, modelError);
          if (candidate) {
            try {
              candidate.dispose();
            } catch {
              // ignore dispose errors
            }
          }
        }
      }

      if (!detectorLoaded) {
        throw (
          lastDetectorError ??
          new Error("Failed to initialize MoveNet detector")
        );
      }
    } catch (err) {
      console.error("❌ Failed to load MoveNet:", err);
      toast.error("Failed to load AI Model");
    }
  };

  // --- 2. DEFINE DETECTION LOOP ---
  const runDetection = async () => {
    if (!isRealTimeActiveRef.current) {
      return;
    }

    if (
      !detectorRef.current ||
      !videoRef.current ||
      videoRef.current.readyState < 2 ||
      videoRef.current.videoWidth === 0 ||
      videoRef.current.videoHeight === 0
    ) {
      animationFrameRef.current = requestAnimationFrame(runDetection);
      return;
    }

    try {
      const poses = await detectorRef.current.estimatePoses(videoRef.current);

      if (poses && poses.length > 0) {
        const rawKeypoints = poses[0].keypoints;
        const keypointConfidence =
          rawKeypoints.reduce((sum, kp) => sum + (kp.score ?? 0), 0) /
          Math.max(1, rawKeypoints.length);
        const confidence = Math.max(poses[0].score || 0, keypointConfidence);
        setLiveConfidence(confidence);

        const customKeypoints = mapMoveNetToCustom(
          rawKeypoints,
          videoRef.current.videoWidth,
          videoRef.current.videoHeight,
        );

        const ideal =
          IDEAL_KEYPOINTS[currentPosture as keyof typeof IDEAL_KEYPOINTS] ||
          IDEAL_KEYPOINTS.salutation;
        const result: PostureScoreResult =
          currentPosture === "marching"
            ? IDEAL_MARCHING_VARIANTS.map((variant) =>
                calculateScore(
                  customKeypoints,
                  [...variant],
                  currentPosture,
                  rawKeypoints,
                ),
              ).reduce((best, cur) => (cur.score > best.score ? cur : best))
            : calculateScore(
                customKeypoints,
                ideal,
                currentPosture,
                rawKeypoints,
              );
        const visiblePointCount = customKeypoints.filter(
          (point) => point.confidence > 0.3,
        ).length;

        const now = Date.now();
        let displayScore: number;
        let displayPassed: boolean;
        let displayCorrections: BodyPartCorrection[];

        if (currentPosture === "marching") {
          // === MARCHING TEMPORAL SMOOTHING ===
          const buf = marchScoreBufferRef.current;
          buf.push(result.score);
          if (buf.length > MARCH_SCORE_BUFFER_SIZE) buf.shift();
          const sorted = [...buf].sort((a, b) => a - b);
          const median =
            sorted.length % 2 === 0
              ? Math.round(
                  (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) /
                    2,
                )
              : sorted[Math.floor(sorted.length / 2)];
          const feetCorrection = result.corrections.find(
            (c) => c.bodyPart === "Feet",
          );
          const hasValidStep =
            feetCorrection?.status === "good" ||
            feetCorrection?.status === "warning";
          if (hasValidStep) {
            marchLastGoodStepAtRef.current = now;
            marchConsecutiveBadRef.current = 0;
            marchLockedPassRef.current = true;
          } else {
            marchConsecutiveBadRef.current++;
          }
          const withinGrace =
            now - marchLastGoodStepAtRef.current < MARCH_GRACE_MS;
          const persistentBad =
            marchConsecutiveBadRef.current >= MARCH_BAD_FRAME_THRESHOLD;
          if (persistentBad && !withinGrace) {
            marchLockedPassRef.current = false;
          }
          displayScore = marchLockedPassRef.current
            ? Math.max(median, 75)
            : median;
          displayPassed = marchLockedPassRef.current || median >= 75;
          if (withinGrace && marchLockedPassRef.current) {
            displayCorrections = result.corrections.map((c) => {
              if (
                c.bodyPart === "Feet" &&
                (c.status === "error" || c.status === "fail")
              ) {
                return {
                  ...c,
                  status: "warning" as const,
                  suggestion: "Step transitioning...",
                  deduction: 0,
                };
              }
              return c;
            });
          } else {
            displayCorrections = result.corrections;
          }
          const prevS = smoothedScoreRef.current;
          const finalS =
            prevS === 0
              ? displayScore
              : Math.round(prevS * 0.6 + displayScore * 0.4);
          smoothedScoreRef.current = finalS;
          displayScore = finalS;
        } else {
          // === STATIC POSTURE SMOOTHING ===
          const prevS = smoothedScoreRef.current;
          displayScore =
            prevS === 0
              ? result.score
              : Math.round(
                  prevS * (1 - SCORE_EMA_ALPHA) +
                    result.score * SCORE_EMA_ALPHA,
                );
          smoothedScoreRef.current = displayScore;
          displayPassed = result.passed;
          displayCorrections = result.corrections;
        }

        setLiveScore(displayScore);
        setDetectedPosture(
          displayScore >= 75 && confidence > 0.5 && visiblePointCount >= 9
            ? "Good"
            : "Adjusting",
        );
        const correctionsJson = displayCorrections
          .map((c) => `${c.bodyPart}:${c.status}`)
          .join(",");
        if (
          correctionsJson !== lastCorrectionsJsonRef.current &&
          now - correctionsDebounceRef.current >
            (currentPosture === "marching" ? 600 : CORRECTIONS_DEBOUNCE_MS)
        ) {
          setLiveCorrections(displayCorrections);
          setLivePassed(displayPassed);
          lastCorrectionsJsonRef.current = correctionsJson;
          correctionsDebounceRef.current = now;
        }
        detectionErrorCountRef.current = 0;
        latestErrorKeypointsRef.current = result.errorKeypointIndices;
        latestWarningKeypointsRef.current = result.warningKeypointIndices;

        drawIdealPoseGuide();
        drawSkeleton(
          customKeypoints,
          result.score,
          canvasRef.current,
          videoRef.current.videoWidth,
          videoRef.current.videoHeight,
          latestErrorKeypointsRef.current,
          latestWarningKeypointsRef.current,
        );
      } else {
        setDetectedPosture("No Pose");
        drawIdealPoseGuide();
      }
    } catch (error) {
      console.error("Detection error:", error);
      detectionErrorCountRef.current += 1;

      // If the heavier model keeps failing at runtime, switch to Lightning automatically.
      if (
        detectionErrorCountRef.current >= 5 &&
        !detectorFallbackInProgressRef.current &&
        detectorModelTypeRef.current !==
          poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING
      ) {
        detectorFallbackInProgressRef.current = true;
        console.warn("⚠️ Switching to MoveNet Lightning after repeated errors");
        try {
          await loadMoveNet(true);
        } finally {
          detectorFallbackInProgressRef.current = false;
          detectionErrorCountRef.current = 0;
        }
      }
    }

    if (isRealTimeActiveRef.current) {
      animationFrameRef.current = requestAnimationFrame(runDetection);
    }
  };

  const { showLoading, hideLoading, updateProgress } = useLoading();
  const {
    playButtonClick,
    playSuccess,
    playError,
    isMusicEnabled,
    toggleMusic,
  } = useAudio();

  const [isScanning, setIsScanning] = useState<boolean>(false);
  const [scanResult, setScanResult] = useState<ScanResult | null>(null);
  const [currentPosture, setCurrentPosture] = useState<string>("salutation");
  const [selectedDrillPreview, setSelectedDrillPreview] = useState<
    string | null
  >(null);
  const [hasSelectedDrill, setHasSelectedDrill] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<CameraError | null>(null);
  const [cameraLoading, setCameraLoading] = useState<boolean>(true);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const cameraSectionRef = useRef<HTMLDivElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [scanCountdown, setScanCountdown] = useState<number | null>(null);

  // Real-time detection states
  const [isRealTimeActive, setIsRealTimeActive] = useState<boolean>(false);
  const [liveScore, setLiveScore] = useState<number | null>(null);
  const [detectedPosture, setDetectedPosture] = useState<string | null>(null);
  const [liveConfidence, setLiveConfidence] = useState<number | null>(null);
  const [isSavingLiveResult, setIsSavingLiveResult] = useState<boolean>(false);
  // Real-time posture coaching state
  const [liveCorrections, setLiveCorrections] = useState<BodyPartCorrection[]>(
    [],
  );
  const [livePassed, setLivePassed] = useState<boolean>(false);
  const latestErrorKeypointsRef = useRef<number[]>([]);
  const latestWarningKeypointsRef = useRef<number[]>([]);
  const animationFrameRef = useRef<number | null>(null);
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);
  const isRealTimeActiveRef = useRef<boolean>(false);
  // [TEMPORAL SMOOTHING] Reduce sensitivity / jitter in score & corrections
  const smoothedScoreRef = useRef<number>(0);
  const SCORE_EMA_ALPHA = 0.35;
  const lastCorrectionsJsonRef = useRef<string>("");
  const correctionsDebounceRef = useRef<number>(0);
  const CORRECTIONS_DEBOUNCE_MS = 400;
  // [MARCHING TEMPORAL TRACKING] Rolling buffer & state machine
  const MARCH_SCORE_BUFFER_SIZE = 8;
  const MARCH_BAD_FRAME_THRESHOLD = 4;
  const MARCH_GRACE_MS = 600;
  const marchScoreBufferRef = useRef<number[]>([]);
  const marchConsecutiveBadRef = useRef<number>(0);
  const marchLastGoodStepAtRef = useRef<number>(0);
  const marchLockedPassRef = useRef<boolean>(false);
  const scoreAnalysisBusyRef = useRef<boolean>(false);
  const lastScoreAnalysisAtRef = useRef<number>(0);
  const latestSkeletonKeypointsRef = useRef<CustomKeypoint[]>([]);
  const latestOverlayScoreRef = useRef<number>(0);
  const lastSaveTimeRef = useRef<number>(0);
  const consecutiveGoodFramesRef = useRef<number>(0);
  const autoSaveCountRef = useRef<number>(0);
  const MANUAL_LIVE_SAVE_COOLDOWN_MS = 5000;
  const LIVE_SAVE_REMINDER_MS = 25000;
  const lastManualSaveAtRef = useRef<number>(0);
  const lastLiveSaveReminderAtRef = useRef<number>(0);
  const lastStatsRefreshRef = useRef<number>(0);
  const STATS_REFRESH_INTERVAL = 30000; // Refresh aggregated stats at most every 30s

  // Camera switching states
  const [currentCamera, setCurrentCamera] = useState<"front" | "back">("front");
  const [availableCameras, setAvailableCameras] = useState<MediaDeviceInfo[]>(
    [],
  );
  const [hasBackCamera, setHasBackCamera] = useState<boolean>(false);
  const [zoomSupported, setZoomSupported] = useState<boolean>(false);
  const [zoomLevel, setZoomLevel] = useState<number>(1);
  const [zoomRange, setZoomRange] = useState<{
    min: number;
    max: number;
    step: number;
  }>({
    min: 1,
    max: 1,
    step: 0.1,
  });
  const zoomLevelRef = useRef<number>(1);
  const pinchDistanceRef = useRef<number | null>(null);
  const pinchStartZoomRef = useRef<number>(1);
  const lastPinchUpdateRef = useRef<number>(0);

  const hasCameraApi =
    typeof navigator !== "undefined" &&
    !!navigator.mediaDevices &&
    typeof navigator.mediaDevices.getUserMedia === "function";
  const isMobileBrowser =
    typeof navigator !== "undefined" &&
    /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  const canAttemptCameraSwitch = hasBackCamera || isMobileBrowser;

  const getCameraUnavailableMessage = (): CameraError => {
    const isInsecureContext =
      typeof window !== "undefined" &&
      !window.isSecureContext &&
      !window.location.hostname.includes("localhost");

    if (isInsecureContext) {
      return {
        title: "Secure Camera Access Required",
        message:
          "This browser blocked camera access because the page is not secure. Open the app using HTTPS (or localhost) to use the camera on mobile.",
        action: "Open app with HTTPS URL",
      };
    }

    return {
      title: "Camera API Unavailable",
      message:
        "This browser or webview does not expose camera APIs for this page. Try Chrome/Edge and ensure camera permission is allowed.",
      action: "Try another browser and allow camera",
    };
  };

  const postureTypes: PostureTypes = {
    salutation: {
      title: "Proper Salutation",
      instructions: "Stand at attention, raise right hand to forehead",
      checkpoints: [
        "Straight posture",
        "Right hand to forehead",
        "Eyes forward",
        "Feet together",
      ],
    },
    marching: {
      title: "Marching Position",
      instructions: "Stand ready for marching command",
      checkpoints: [
        "Upright posture",
        "Arms at sides",
        "Weight balanced",
        "Ready stance",
      ],
    },
    attention: {
      title: "At Attention",
      instructions: "Stand perfectly straight with arms at sides",
      checkpoints: [
        "Straight spine",
        "Arms at sides",
        "Heels together",
        "Eyes forward",
      ],
    },
  };

  // Function to check local ONNX posture model availability
  const checkApiStatus = async () => {
    try {
      console.log("🔍 Checking local posture model status...");

      const status = hybridPostureService.getStatus();
      if (status.localReady) {
        console.log("✅ Local models available - offline mode ready");
        return;
      }

      const modelsAvailable =
        await hybridPostureService.checkLocalModelsAvailable();
      if (modelsAvailable) {
        console.log("✅ Local ONNX model file is accessible");
      } else {
        console.log("⚠️ Local ONNX model file is unavailable");
      }
    } catch (error) {
      console.log("❌ Local model status check failed:", error);
    }
  };

  const {
    fetchWeeklyStats,
    updateWeeklyProgress,
    checkAndRunWeeklyAggregation,
  } = useScanHistory();

  // --- 4. INITIALIZATION EFFECT ---
  useEffect(() => {
    if (!hasSelectedDrill) return;

    const initializeCamera = async () => {
      showLoading("🏗️ INITIALIZING SYSTEM", "Loading posture AI & Camera...", {
        showProgress: true,
        progress: 0,
      });

      try {
        updateProgress(20);

        // [SKELETON VISUALIZATION] Keep MoveNet loaded for live skeleton overlay.
        console.log("🔄 Initializing MoveNet skeleton visualizer...");
        await loadMoveNet();

        // [SCORING UPGRADE] Hybrid/local scorer remains the source of score/save logic.
        console.log("🔄 Initializing hybrid/local posture scorer...");
        // [DETECTION FIX] Load ONNX posture model before any real-time analysis.
        // Without this, hybrid service returns fallback (0% / no person detected).
        await hybridPostureService.initialize("nano");

        updateProgress(50);
        const cameraInfo = await detectCameras();

        updateProgress(70);
        const initialCamera =
          isMobileBrowser && cameraInfo.hasBackCamera ? "back" : "front";
        setCurrentCamera(initialCamera);
        await startCamera(initialCamera);

        // Optional: Keep stats fetching if you still use it
        updateProgress(85);
        await fetchWeeklyStats();

        updateProgress(92);
        await checkApiStatus();

        updateProgress(100);

        // Brief delay to show completion
        await new Promise((resolve) => setTimeout(resolve, 500));
      } catch (error) {
        console.error("Error during camera initialization:", error);
      } finally {
        hideLoading();
      }
    };

    initializeCamera();

    // Ensure music is playing (trigger user interaction)
    const ensureMusic = () => {
      if (!isMusicEnabled) {
        toggleMusic();
      }
    };

    const handleInteraction = () => {
      ensureMusic();
      document.removeEventListener("click", handleInteraction);
    };
    document.addEventListener("click", handleInteraction);

    return () => {
      if (streamRef.current) {
        streamRef.current
          .getTracks()
          .forEach((track: MediaStreamTrack) => track.stop());
        streamRef.current = null;
      }
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
      if (detectorRef.current) {
        detectorRef.current.dispose();
        detectorRef.current = null;
      }
    };
  }, [hasSelectedDrill]);

  // Weekly aggregation effect - runs when component mounts and checks for user session
  useEffect(() => {
    const runWeeklyAggregationCheck = async () => {
      try {
        const {
          data: { session },
        } = await supabase.auth.getSession();
        if (session?.user) {
          console.log("🗓️ Checking if weekly aggregation is needed...");
          await checkAndRunWeeklyAggregation(session.user.id);
        }
      } catch (error) {
        console.error("Error in weekly aggregation check:", error);
      }
    };

    runWeeklyAggregationCheck();

    // Also set up a daily check (every 24 hours) for ongoing aggregation
    const dailyAggregationCheck = setInterval(
      runWeeklyAggregationCheck,
      24 * 60 * 60 * 1000,
    );

    return () => {
      clearInterval(dailyAggregationCheck);
    };
  }, []);

  // Handle scan trigger when countdown completes
  useEffect(() => {
    if (scanCountdown === 0) {
      handleScan();
      setScanCountdown(null); // Reset to prevent multiple triggers
    }
  }, [scanCountdown]); // handleScan is stable, can omit from deps

  // Handle loading state when scanning starts
  useEffect(() => {
    if (isScanning) {
      showLoading(
        "🎯 TACTICAL SCAN IN PROGRESS...",
        "Capturing image data...",
        { showProgress: true, progress: 0 },
      );
    }
  }, [isScanning, showLoading]);

  // Show ideal pose guide when posture changes or when not detecting
  useEffect(() => {
    const showGuide = () => {
      if (
        !isRealTimeActive &&
        videoRef.current &&
        videoRef.current.readyState >= 2
      ) {
        setTimeout(() => drawIdealPoseGuide(), 200);
      }
    };

    showGuide();

    // Also show guide when video metadata loads
    const video = videoRef.current;
    if (video) {
      video.addEventListener("loadedmetadata", showGuide);
      return () => video.removeEventListener("loadedmetadata", showGuide);
    }
  }, [currentPosture, isRealTimeActive]);

  // Function to detect available cameras
  const detectCameras = async (): Promise<{ hasBackCamera: boolean }> => {
    try {
      if (!hasCameraApi) {
        const unavailableError = getCameraUnavailableMessage();
        setCameraError(unavailableError);
        setHasBackCamera(false);
        setAvailableCameras([]);
        return { hasBackCamera: false };
      }

      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(
        (device) => device.kind === "videoinput",
      );
      setAvailableCameras(videoDevices);

      // Check if there's a back camera
      const backCamera = videoDevices.find(
        (device) =>
          device.label.toLowerCase().includes("back") ||
          device.label.toLowerCase().includes("rear") ||
          device.label.toLowerCase().includes("environment"),
      );

      const hasBackDetected = !!backCamera || videoDevices.length > 1;
      setHasBackCamera(hasBackDetected);
      console.log("📷 Available cameras:", videoDevices.length);
      console.log("📷 Back camera detected:", hasBackDetected);
      return { hasBackCamera: hasBackDetected };
    } catch (error) {
      console.error("Error detecting cameras:", error);
      return { hasBackCamera: false };
    }
  };

  // Function to switch camera
  const switchCamera = async () => {
    playButtonClick();
    showLoading("📹 CAMERA SWITCH", "Switching camera view...", {
      showProgress: true,
      progress: 0,
    });

    const newCamera = currentCamera === "front" ? "back" : "front";
    setCurrentCamera(newCamera);
    console.log("🔄 Switching to", newCamera, "camera");

    updateProgress(50);

    try {
      await startCamera(newCamera);
      updateProgress(100);

      // Brief delay to show completion
      await new Promise((resolve) => setTimeout(resolve, 300));

      // Show success toast
      playSuccess();
      toast.success(`📹 Camera switched to ${newCamera} view!`, {
        icon: newCamera === "front" ? "🤳" : "📷",
      });
    } catch (error) {
      console.error("Error switching camera:", error);
      playError();
      toast.error("❌ Failed to switch camera. Please try again.");
    } finally {
      hideLoading();
    }
  };

  const initializeZoomControls = (videoTrack: MediaStreamTrack) => {
    const capabilities =
      (videoTrack.getCapabilities?.() as MediaTrackCapabilities & {
        zoom?: { min?: number; max?: number; step?: number };
      }) || { zoom: undefined };

    if (
      capabilities.zoom &&
      typeof capabilities.zoom.min === "number" &&
      typeof capabilities.zoom.max === "number"
    ) {
      const min = capabilities.zoom.min;
      const max = capabilities.zoom.max;
      const step =
        typeof capabilities.zoom.step === "number" && capabilities.zoom.step > 0
          ? capabilities.zoom.step
          : 0.1;
      const settings = videoTrack.getSettings() as MediaTrackSettings & {
        zoom?: number;
      };
      const currentZoom =
        typeof settings.zoom === "number" ? settings.zoom : min > 0 ? min : 1;

      setZoomSupported(true);
      setZoomRange({ min, max, step });
      setZoomLevel(Math.max(min, Math.min(max, currentZoom)));
    } else {
      setZoomSupported(false);
      setZoomRange({ min: 1, max: 1, step: 0.1 });
      setZoomLevel(1);
    }
  };

  const applyZoom = async (requestedZoom: number) => {
    if (!streamRef.current || !zoomSupported) return;

    const videoTrack = streamRef.current.getVideoTracks()[0];
    if (!videoTrack) return;

    const clampedZoom = Math.max(
      zoomRange.min,
      Math.min(zoomRange.max, requestedZoom),
    );

    try {
      await videoTrack.applyConstraints({
        advanced: [{ zoom: clampedZoom } as MediaTrackConstraintSet],
      });
      setZoomLevel(clampedZoom);
    } catch (error) {
      console.warn("Zoom adjustment failed:", error);
      setZoomSupported(false);
      toast.error("Zoom adjustment is not supported on this device.");
    }
  };

  useEffect(() => {
    zoomLevelRef.current = zoomLevel;
  }, [zoomLevel]);

  const getTouchDistance = (
    touches: TouchEvent<HTMLDivElement>["touches"],
  ): number => {
    if (touches.length < 2) return 0;
    const [firstTouch, secondTouch] = [touches[0], touches[1]];
    const dx = secondTouch.clientX - firstTouch.clientX;
    const dy = secondTouch.clientY - firstTouch.clientY;
    return Math.sqrt(dx * dx + dy * dy);
  };

  const handleCameraTouchStart = (event: TouchEvent<HTMLDivElement>) => {
    if (!zoomSupported || event.touches.length < 2) return;
    pinchDistanceRef.current = getTouchDistance(event.touches);
    pinchStartZoomRef.current = zoomLevelRef.current;
    event.preventDefault();
  };

  const handleCameraTouchMove = (event: TouchEvent<HTMLDivElement>) => {
    if (
      !zoomSupported ||
      event.touches.length < 2 ||
      !pinchDistanceRef.current
    ) {
      return;
    }

    const currentDistance = getTouchDistance(event.touches);
    if (currentDistance <= 0) return;

    const now = Date.now();
    if (now - lastPinchUpdateRef.current < 50) return;
    lastPinchUpdateRef.current = now;

    const distanceRatio = currentDistance / pinchDistanceRef.current;
    const nextZoom = pinchStartZoomRef.current * distanceRatio;
    const zoomDelta = Math.abs(nextZoom - zoomLevelRef.current);
    if (zoomDelta >= Math.max(zoomRange.step / 2, 0.02)) {
      void applyZoom(nextZoom);
    }
    event.preventDefault();
  };

  const handleCameraTouchEnd = () => {
    pinchDistanceRef.current = null;
    pinchStartZoomRef.current = zoomLevelRef.current;
  };

  const startCamera = async (
    cameraType: "front" | "back" = "front",
  ): Promise<void> => {
    if (streamRef.current) {
      streamRef.current
        .getTracks()
        .forEach((track: MediaStreamTrack) => track.stop());
    }

    try {
      setCameraLoading(true);
      setCameraError(null);

      if (!hasCameraApi) {
        setCameraError(getCameraUnavailableMessage());
        setCameraLoading(false);
        return;
      }

      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(
        (device) => device.kind === "videoinput",
      );

      if (videoDevices.length === 0) {
        setCameraError({
          title: "No Camera Found",
          message: "No camera devices detected on this device.",
          action: "Connect a camera and refresh",
        });
        return;
      }

      // Use simple constraints - avoid strict aspectRatio which causes digital zoom/crop on mobile
      const prefersPortrait = isMobileBrowser;
      const videoConstraints: MediaTrackConstraints = {
        width: prefersPortrait
          ? { ideal: 720 }
          : { ideal: 1280 },
        height: prefersPortrait
          ? { ideal: 1280 }
          : { ideal: 720 },
        frameRate: { ideal: 30 },
      };

      if (cameraType === "front") {
        videoConstraints.facingMode = "user";
      } else {
        // Try environment (back) camera first, fallback to any available camera
        try {
          videoConstraints.facingMode = { exact: "environment" };
        } catch {
          // If exact environment fails, try ideal
          videoConstraints.facingMode = { ideal: "environment" };
        }
      }

      let stream: MediaStream;

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraints,
        });
      } catch (error) {
        // Fallback: minimal constraints, let the camera use its natural FOV
        console.warn("Specific camera failed, trying fallback:", error);
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode:
              cameraType === "front" ? "user" : { ideal: "environment" },
          },
        });
      }

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          setCameraLoading(false);
          // Update current camera state based on actual stream
          const videoTrack = stream.getVideoTracks()[0];
          const settings = videoTrack.getSettings();
          if (settings.facingMode) {
            setCurrentCamera(settings.facingMode === "user" ? "front" : "back");
          }
          // Re-check devices after permission is granted. Some mobile browsers
          // only expose complete camera info after an active stream exists.
          void detectCameras();
          initializeZoomControls(videoTrack);
        };
      }
    } catch (error: unknown) {
      console.error("Camera access error:", error);

      if (error instanceof Error) {
        if (error.name === "NotAllowedError") {
          setCameraError({
            title: "Camera Access Denied",
            message:
              "Camera permission was denied. Please allow camera access to use the scanner.",
            action: "Allow camera access in browser settings",
          });
        } else {
          setCameraError({
            title: "Camera Error",
            message: `Unable to access camera: ${error.message}`,
            action: "Check camera connection and try again",
          });
        }
      } else {
        setCameraError({
          title: "Unknown Error",
          message: "An unknown error occurred while accessing the camera.",
          action: "Refresh the page and try again",
        });
      }
      setCameraLoading(false);
    }
  };

  const captureImage = (): string | null => {
    console.log("📸 Capturing image at:", new Date().toLocaleTimeString());
    if (!videoRef.current) return null;

    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");

    if (!context) return null;

    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;

    context.drawImage(videoRef.current, 0, 0);
    return canvas.toDataURL("image/jpeg");
  };

  // Draw ideal reference pose as guide overlay (shown BEFORE/DURING detection)
  const drawIdealPoseGuide = () => {
    renderIdealPoseGuide(canvasRef.current, videoRef.current);
  };

  // Start/stop real-time detection
  const toggleRealTimeDetection = async () => {
    playButtonClick();

    if (isRealTimeActive) {
      // Stop real-time detection
      console.log("🛑 STOPPING real-time detection...");

      // Update ref FIRST to stop async operations immediately
      isRealTimeActiveRef.current = false;
      setIsRealTimeActive(false);

      // Clear all scheduled callbacks
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
        animationFrameRef.current = null;
      }
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }

      setLiveScore(null);
      setDetectedPosture(null);
      setLiveConfidence(null);
      latestSkeletonKeypointsRef.current = [];
      latestOverlayScoreRef.current = 0;
      scoreAnalysisBusyRef.current = false;
      lastScoreAnalysisAtRef.current = 0;
      consecutiveGoodFramesRef.current = 0;
      autoSaveCountRef.current = 0;
      // Reset marching temporal state
      marchScoreBufferRef.current = [];
      marchConsecutiveBadRef.current = 0;
      marchLastGoodStepAtRef.current = 0;
      marchLockedPassRef.current = false;
      smoothedScoreRef.current = 0;

      // Show ideal pose guide when detection stops
      setTimeout(() => drawIdealPoseGuide(), 100);

      console.log("✅ Real-time detection STOPPED");
    } else {
      // Start real-time detection
      console.log("▶️ STARTING real-time detection...");

      // [SKELETON VISUALIZATION] Ensure MoveNet is available each time
      // the cadet starts real-time mode (recovery after hot-reload/dispose).
      if (!detectorRef.current) {
        await loadMoveNet();
      }

      playSuccess();

      // Update ref FIRST before starting
      isRealTimeActiveRef.current = true;
      setIsRealTimeActive(true);
      lastSaveTimeRef.current = 0; // Reset save timer
      latestSkeletonKeypointsRef.current = [];
      latestOverlayScoreRef.current = 0;
      scoreAnalysisBusyRef.current = false;
      lastScoreAnalysisAtRef.current = 0;
      consecutiveGoodFramesRef.current = 0;
      // Reset marching temporal state on start
      marchScoreBufferRef.current = [];
      marchConsecutiveBadRef.current = 0;
      marchLastGoodStepAtRef.current = 0;
      marchLockedPassRef.current = false;
      smoothedScoreRef.current = 0;
      autoSaveCountRef.current = 0;
      lastStatsRefreshRef.current = 0;
      console.log("✅ Real-time detection STARTED");
    }
  };

  // Save posture result to database
  const savePostureResult = async (
    result: {
      overall_score: number;
      success: boolean;
      feedback: string;
      confidence?: number;
    },
    postureType: string,
  ) => {
    try {
      const {
        data: { session },
      } = await supabase.auth.getSession();
      if (!session?.user) {
        console.log("No user session, skipping save");
        return;
      }

      const { error: scanError } = await supabase.from("scan_history").insert([
        {
          user_id: session.user.id,
          posture_type: postureType,
          score: result.overall_score,
          success: result.success,
          feedback: result.feedback,
        },
      ]);

      if (scanError) {
        console.error("Error saving scan result:", scanError);
      } else {
        console.log("✅ Posture result saved to database");
        // Throttle expensive aggregate refresh to reduce UI lag.
        const now = Date.now();
        if (now - lastStatsRefreshRef.current >= STATS_REFRESH_INTERVAL) {
          await updateWeeklyProgress(session.user.id);
          await fetchWeeklyStats();
          lastStatsRefreshRef.current = now;
        }
      }
    } catch (error) {
      console.error("Error in savePostureResult:", error);
    }
  };

  const handleManualLiveSave = async () => {
    if (isSavingLiveResult) return;

    if (!isRealTimeActive || liveScore === null) {
      toast.error("Start live detection first before saving a result.");
      return;
    }

    const now = Date.now();
    if (now - lastManualSaveAtRef.current < MANUAL_LIVE_SAVE_COOLDOWN_MS) {
      toast("Please wait a few seconds before saving again.", { icon: "⏱️" });
      return;
    }

    try {
      setIsSavingLiveResult(true);
      await savePostureResult(
        {
          overall_score: liveScore,
          success: liveScore >= 75,
          feedback: `Manual live save (${detectedPosture ?? "In progress"})`,
          confidence: liveConfidence ?? 0,
        },
        currentPosture,
      );

      lastManualSaveAtRef.current = now;
      lastLiveSaveReminderAtRef.current = now;
      playSuccess();
      toast.success(
        `💾 Saved ${currentPosture.toUpperCase()} result (${liveScore}%)`,
      );
    } catch (error) {
      console.error("Error in handleManualLiveSave:", error);
      toast.error("Failed to save live result.");
    } finally {
      setIsSavingLiveResult(false);
    }
  };

  // Effect to manage real-time detection lifecycle
  useEffect(() => {
    // Sync ref with state
    isRealTimeActiveRef.current = isRealTimeActive;

    if (isRealTimeActive) {
      // [SCORING UPGRADE] Keep one live scoring loop active.
      runDetection();
    }

    return () => {
      // Cleanup on unmount or when switching postures
      isRealTimeActiveRef.current = false;
      consecutiveGoodFramesRef.current = 0;
      autoSaveCountRef.current = 0;
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
    };
  }, [isRealTimeActive, currentPosture]);

  useEffect(() => {
    if (!isRealTimeActive || liveScore === null) return;

    const now = Date.now();
    if (now - lastLiveSaveReminderAtRef.current >= LIVE_SAVE_REMINDER_MS) {
      toast("Tap Save Result to record weekly stats.", {
        icon: "💾",
        duration: 2500,
      });
      lastLiveSaveReminderAtRef.current = now;
    }
  }, [isRealTimeActive, liveScore]);

  const handleScan = async (): Promise<void> => {
    const scanId = Date.now();
    console.log(`🎯 Starting scan #${scanId}`);

    // Prevent multiple simultaneous scans
    if (isScanning) {
      console.log(`🚫 Scan #${scanId} blocked - scan already in progress`);
      return;
    }

    setIsScanning(true);

    const imageData = captureImage();

    if (!imageData) {
      setScanResult({
        success: false,
        score: 0,
        feedback: "Failed to capture image",
      });
      setIsScanning(false);
      hideLoading();
      return;
    }

    updateProgress(25);

    try {
      const response = await fetch(imageData);
      const blob = await response.blob();

      // Convert blob to base64 for the new workflow API
      const base64Data = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => {
          const base64 = reader.result as string;
          resolve(base64);
        };
        reader.readAsDataURL(blob);
      });

      updateProgress(50);

      // Use Hybrid Posture Service (Local Models → API → Fallback)
      let scanResult;

      console.log(
        "🚀 Analyzing posture with hybrid service... (SCAN ID:",
        Date.now(),
        ")",
      );

      try {
        const hybridResult = await hybridPostureService.analyzePosture(
          base64Data,
          currentPosture as "salutation" | "marching" | "attention",
        );

        updateProgress(75);

        // Log actual model score
        console.log(
          `✅ Scan complete | Score: ${hybridResult.overall_score}% | Source: ${hybridResult.source} | Model: ${hybridResult.model_used} | Confidence: ${(hybridResult.confidence * 100).toFixed(0)}%`,
        );

        scanResult = {
          success: hybridResult.success,
          score: hybridResult.overall_score,
          feedback:
            hybridResult.feedback +
            ` [${hybridResult.source === "local" ? "📱 Local AI" : hybridResult.source === "api" ? "☁️ Cloud API" : "🔄 Offline"}]`,
          posture: currentPosture,
          confidence: hybridResult.confidence,
          recommendations: hybridResult.recommendations,
          timestamp: hybridResult.timestamp,
          image: imageData,
        };
      } catch (error) {
        console.error("❌ Hybrid service failed completely:", error);

        updateProgress(60);

        // Return zero score when everything fails
        scanResult = {
          success: false,
          score: 0,
          feedback: `Unable to analyze posture - detection failed [⚠️ Error]`,
          posture: currentPosture,
          confidence: 0,
          recommendations: [
            "Check camera permissions",
            "Ensure good lighting",
            "Position full body in frame",
            "Try again",
          ],
          timestamp: new Date().toISOString(),
          image: imageData,
        };

        console.log("❌ Detection failed, returning zero score");
      }

      updateProgress(85);

      setScanResult(scanResult);

      // Show toast notification based on scan result
      if (scanResult.success) {
        toast.success(`🎯 EXCELLENT POSTURE! Score: ${scanResult.score}%`, {
          duration: 5000,
          icon: "🏆",
        });
      } else {
        toast.error(
          `📊 Posture needs improvement. Score: ${scanResult.score}%`,
          {
            duration: 5000,
            icon: "💪",
          },
        );
      }

      // Save scan result to database - this will trigger weekly_progress update automatically
      try {
        const {
          data: { session },
        } = await supabase.auth.getSession();
        if (session?.user && scanResult) {
          const { error: scanError } = await supabase
            .from("scan_history")
            .insert([
              {
                user_id: session.user.id,
                posture_type: currentPosture,
                score: scanResult.score,
                success: scanResult.success,
                feedback: scanResult.feedback,
              },
            ]);

          if (scanError) {
            console.error("Error saving scan result:", scanError);
            toast.error("⚠️ Scan completed but failed to save to history", {
              duration: 4000,
            });
            setScanResult({
              ...scanResult,
              feedback:
                scanResult.feedback + " (Note: Result not saved to history)",
            });
          } else {
            console.log(
              "Scan result saved successfully to scan_history and weekly_progress updated automatically",
            );
            updateProgress(95);
            await updateWeeklyProgress(session.user.id);
            await fetchWeeklyStats();

            // Show database save success (only for successful scans to avoid spam)
            if (scanResult.success) {
              setTimeout(() => {
                toast.success("💾 Scan result saved to history!", {
                  duration: 3000,
                  icon: "✅",
                });
              }, 1000); // Delay to not interfere with main scan result toast
            }
          }
        }
      } catch (dbError) {
        console.error("Error saving scan result:", dbError);
        toast.error(
          "🔌 Database connection error. Scan completed but not saved.",
          {
            duration: 5000,
          },
        );
        if (scanResult) {
          setScanResult({
            ...scanResult,
            feedback:
              scanResult.feedback + " (Note: Result not saved to history)",
          });
        }
      }

      updateProgress(100);

      // Brief delay to show completion
      await new Promise((resolve) => setTimeout(resolve, 500));
    } catch (error) {
      console.error("Error in handleScan:", error);
      setScanResult({
        success: false,
        score: 0,
        feedback: "Error during scanning process",
        posture: currentPosture,
      });
    } finally {
      console.log(`✅ Scan completed, setting isScanning to false`);
      setIsScanning(false);
      hideLoading();
    }
  };

  // Legacy countdown scan function (kept for potential future use)
  // const handleScanWithCountdown = () => {
  //   if (isScanning || scanCountdown !== null) {
  //     console.log('🚫 Scan or countdown already in progress, ignoring...')
  //     return
  //   }
  //   setScanCountdown(5)
  //   setScanResult(null)
  //   const countdown = setInterval(() => {
  //     setScanCountdown((prev) => {
  //       if (prev === null || prev <= 1) {
  //         clearInterval(countdown)
  //         return 0
  //       }
  //       return prev - 1
  //     })
  //   }, 1000)
  // }

  const resetScan = () => {
    setScanResult(null);
    setScanCountdown(null);
  };

  const retryCamera = () => {
    setCameraError(null);
    startCamera(currentCamera);
  };

  const focusCameraSection = () => {
    const cameraSection = cameraSectionRef.current;
    if (!cameraSection) return;

    requestAnimationFrame(() => {
      cameraSection.scrollIntoView({
        behavior: "smooth",
        block: "start",
      });
    });
  };

  const handleExitToDrillSelection = () => {
    playButtonClick();

    isRealTimeActiveRef.current = false;
    setIsRealTimeActive(false);

    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }

    setLiveScore(null);
    setDetectedPosture(null);
    setLiveConfidence(null);
    setScanResult(null);
    setScanCountdown(null);
    consecutiveGoodFramesRef.current = 0;
    autoSaveCountRef.current = 0;

    setSelectedDrillPreview(null);
    setHasSelectedDrill(false);
  };

  const handleChooseDrillPreview = (drillKey: string) => {
    playButtonClick();
    setSelectedDrillPreview(drillKey);
  };

  const handleProceedToScanner = () => {
    if (!selectedDrillPreview) return;
    playButtonClick();
    setCurrentPosture(selectedDrillPreview);
    setHasSelectedDrill(true);
    consecutiveGoodFramesRef.current = 0;
    focusCameraSection();
  };

  return (
    <div
      className={
        hasSelectedDrill
          ? "h-[calc(100dvh-4rem)] overflow-hidden bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 text-white flex flex-col"
          : "min-h-[calc(100dvh-4rem)] bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 text-white flex flex-col pb-6"
      }
    >
      {!hasSelectedDrill && (
        <>
          {/* Header */}
          <div className="bg-gradient-to-r from-emerald-600 to-emerald-700 shadow-2xl shadow-emerald-500/20 flex-shrink-0">
            <div className="max-w-5xl mx-auto px-4 py-4 relative">
              {/* Music Toggle Button */}
              <button
                onClick={() => {
                  playButtonClick();
                  toggleMusic();
                }}
                className="absolute top-1/2 right-4 -translate-y-1/2 w-9 h-9 bg-emerald-800/50 hover:bg-emerald-700/60 rounded-lg flex items-center justify-center transition-all duration-200 border border-emerald-500/30 hover:border-emerald-300/60"
                title={isMusicEnabled ? "Music On" : "Music Off"}
                aria-label={isMusicEnabled ? "Music On" : "Music Off"}
              >
                <span className="text-lg">
                  {isMusicEnabled ? "🔊" : "🔇"}
                </span>
              </button>

              <h1 className="text-xl sm:text-2xl font-black text-center text-white mb-1 px-10">
                🎯 TACTICAL POSTURE SCANNER
              </h1>
              <p className="text-emerald-100 text-center text-xs font-medium">
                Local On-Device AI • Real-Time Posture Coaching
              </p>
            </div>
          </div>
        </>
      )}

      {!hasSelectedDrill ? (
        <div className="flex-1 w-full px-4 py-4 md:py-6 flex flex-col md:justify-center">
          {/* Mobile Layout (< md): cohesive flow with checkpoints, primary CTA, and guide */}
          <div className="md:hidden max-w-4xl w-full mx-auto flex flex-col gap-4">
            <div className="space-y-3">
              <div className="flex items-center justify-between px-1">
                <p className="text-[11px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
                  Select a Drill
                </p>
                <span className="text-[11px] text-slate-400">
                  Tap a drill to begin
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3">
                {Object.entries(postureTypes).map(([key, posture]) => {
                  const isSelected = selectedDrillPreview === key;
                  return (
                    <button
                      key={`mobile-${key}`}
                      onClick={() => handleChooseDrillPreview(key)}
                      className={`group relative w-full rounded-2xl border p-4 transition-all duration-200 flex flex-col gap-2.5 text-left active:scale-[0.99] ${
                        isSelected
                          ? "bg-emerald-500/12 border-emerald-400/70 shadow-lg shadow-emerald-500/15"
                          : "bg-slate-900/80 border-white/10 hover:border-emerald-400/50 hover:bg-emerald-500/10"
                      }`}
                    >
                      <div className="flex items-center gap-3.5 w-full">
                        <div
                          className={`w-12 h-12 rounded-xl shrink-0 flex items-center justify-center border transition-colors ${
                            isSelected
                              ? "bg-emerald-500/20 border-emerald-400/50"
                              : "bg-slate-800/90 border-white/10 group-hover:border-emerald-400/40 group-hover:bg-emerald-500/15"
                          }`}
                        >
                          <span
                            className="text-2xl leading-none"
                            aria-hidden="true"
                          >
                            {key === "salutation"
                              ? "🫡"
                              : key === "marching"
                                ? "🚶"
                                : "🧍"}
                          </span>
                        </div>

                        <div className="min-w-0 flex-1">
                          <div className="flex items-center gap-2">
                            <span className="text-white font-bold text-base leading-tight block">
                              {posture.title}
                            </span>
                            {isSelected && (
                              <span className="text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-emerald-400/20 text-emerald-300 border border-emerald-400/30">
                                Selected
                              </span>
                            )}
                          </div>
                          <p className="text-slate-400 text-xs mt-1 leading-snug">
                            {posture.instructions}
                          </p>
                        </div>

                        {isSelected ? (
                          <span className="w-6 h-6 rounded-full bg-emerald-400 text-slate-950 font-black text-xs flex items-center justify-center shrink-0">
                            ✓
                          </span>
                        ) : (
                          <svg
                            className="w-5 h-5 shrink-0 text-slate-500 group-hover:text-emerald-400 transition-colors"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth={2}
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            viewBox="0 0 24 24"
                            aria-hidden="true"
                          >
                            <path d="M9 18l6-6-6-6" />
                          </svg>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {selectedDrillPreview ? (
              <div className="rounded-2xl border border-emerald-500/35 bg-slate-900/90 backdrop-blur-xl p-4 space-y-4 shadow-2xl shadow-emerald-500/10">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <p className="text-[10px] font-bold tracking-[0.16em] text-emerald-400 uppercase">
                      Drill Reference Preview
                    </p>
                    <h3 className="text-white font-extrabold text-base mt-0.5">
                      {postureTypes[selectedDrillPreview]?.title}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => {
                      playButtonClick();
                      setSelectedDrillPreview(null);
                    }}
                    className="text-xs font-semibold text-slate-400 hover:text-white px-2.5 py-1 rounded-lg bg-slate-800/80 border border-white/10"
                  >
                    Clear
                  </button>
                </div>

                {/* Reference Pose Image(s) */}
                {selectedDrillPreview === "marching" ? (
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="rounded-xl bg-slate-950/80 border border-white/10 p-2 flex flex-col items-center">
                      <img
                        src={leftMarchingPreviewImg}
                        alt="Left Marching reference posture"
                        className="w-full h-44 object-contain rounded-lg"
                      />
                      <span className="text-[11px] font-semibold text-emerald-300 mt-1.5">
                        Left Step
                      </span>
                    </div>
                    <div className="rounded-xl bg-slate-950/80 border border-white/10 p-2 flex flex-col items-center">
                      <img
                        src={rightMarchingPreviewImg}
                        alt="Right Marching reference posture"
                        className="w-full h-44 object-contain rounded-lg"
                      />
                      <span className="text-[11px] font-semibold text-emerald-300 mt-1.5">
                        Right Step
                      </span>
                    </div>
                  </div>
                ) : (
                  <div className="rounded-xl bg-slate-950/80 border border-white/10 p-2.5 flex justify-center">
                    <img
                      src={
                        selectedDrillPreview === "salutation"
                          ? salutingPreviewImg
                          : attentionPreviewImg
                      }
                      alt={`${postureTypes[selectedDrillPreview]?.title} reference posture`}
                      className="max-h-56 w-auto object-contain rounded-lg"
                    />
                  </div>
                )}

                {/* Checkpoints */}
                <div className="space-y-1.5">
                  <p className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                    Key Checkpoints
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {postureTypes[selectedDrillPreview]?.checkpoints.map(
                      (cp) => (
                        <span
                          key={cp}
                          className="text-[11px] font-medium px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-200 border border-emerald-400/25"
                        >
                          ✓ {cp}
                        </span>
                      ),
                    )}
                  </div>
                </div>

                <p className="text-[11px] text-slate-400 bg-slate-950/60 border border-white/5 rounded-xl px-3 py-2">
                  Tip: Step 2–3 meters back so your full body (head to feet)
                  fits inside the camera frame.
                </p>

                <button
                  type="button"
                  onClick={handleProceedToScanner}
                  className="w-full py-3.5 px-5 rounded-xl bg-gradient-to-r from-emerald-500 to-emerald-600 hover:from-emerald-400 hover:to-emerald-500 active:scale-[0.99] text-slate-950 font-black text-sm tracking-wide shadow-lg shadow-emerald-500/25 flex items-center justify-center gap-2 transition-all"
                >
                  <span>Proceed to Scanner</span>
                  <svg
                    className="w-4 h-4"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={2.5}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    viewBox="0 0 24 24"
                    aria-hidden="true"
                  >
                    <path d="M5 12h14" />
                    <path d="m12 5 7 7-7 7" />
                  </svg>
                </button>
              </div>
            ) : (
              <div className="rounded-2xl border border-white/10 bg-slate-900/70 p-3.5">
                <p className="text-[11px] font-bold tracking-[0.16em] text-slate-400 uppercase mb-3">
                  How It Works
                </p>
                <div className="grid grid-cols-3 gap-2.5">
                  <div className="rounded-xl bg-slate-950/60 border border-white/5 p-2.5">
                    <div className="w-6 h-6 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 text-xs font-black flex items-center justify-center mb-2">
                      1
                    </div>
                    <div className="text-white text-xs font-bold">Select</div>
                    <p className="text-slate-400 text-[11px] leading-snug mt-0.5">
                      Pick a drill above
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950/60 border border-white/5 p-2.5">
                    <div className="w-6 h-6 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 text-xs font-black flex items-center justify-center mb-2">
                      2
                    </div>
                    <div className="text-white text-xs font-bold">Preview</div>
                    <p className="text-slate-400 text-[11px] leading-snug mt-0.5">
                      Review target posture
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950/60 border border-white/5 p-2.5">
                    <div className="w-6 h-6 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 text-xs font-black flex items-center justify-center mb-2">
                      3
                    </div>
                    <div className="text-white text-xs font-bold">Scan</div>
                    <p className="text-slate-400 text-[11px] leading-snug mt-0.5">
                      Follow live coaching
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Desktop / Web Layout (md+): classic wide 3-column SELECT DRILL + inline Preview or HOW IT WORKS */}
          <div className="hidden md:flex flex-col gap-4 max-w-5xl w-full mx-auto">
            <div className="rounded-3xl border border-emerald-500/20 bg-gradient-to-br from-slate-900/95 via-slate-900/80 to-slate-800/85 p-5 shadow-2xl">
              <h2 className="text-2xl font-black tracking-wide text-emerald-400">
                SELECT DRILL
              </h2>
              <p className="text-slate-300 text-sm mt-1 mb-4">
                Choose a drill to preview the reference posture before scanning
              </p>

              <div className="grid grid-cols-3 gap-3">
                {Object.entries(postureTypes).map(([key, posture]) => {
                  const isSelected = selectedDrillPreview === key;
                  const drillIcon =
                    key === "salutation"
                      ? "🫡"
                      : key === "marching"
                        ? "🚶"
                        : "🧍";

                  return (
                    <button
                      key={`desktop-${key}`}
                      onClick={() => handleChooseDrillPreview(key)}
                      className={`relative w-full rounded-2xl border p-4 min-h-[128px] transition-all duration-200 flex flex-col items-center justify-center text-center ${
                        isSelected
                          ? "bg-emerald-500/15 border-emerald-400 shadow-lg shadow-emerald-500/20"
                          : "bg-slate-800/75 border-slate-600/80 hover:border-emerald-400/70 hover:bg-emerald-500/10"
                      }`}
                    >
                      <div className="text-3xl mb-2">{drillIcon}</div>
                      <div className="text-white font-extrabold text-lg leading-tight text-center">
                        {posture.title}
                      </div>
                      {isSelected && (
                        <span className="absolute top-3 right-3 w-7 h-7 rounded-full bg-emerald-400 text-slate-900 font-black text-sm flex items-center justify-center">
                          ✓
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>

            {selectedDrillPreview ? (
              <div className="rounded-3xl border border-emerald-500/35 bg-gradient-to-br from-slate-900/95 via-slate-900/85 to-slate-800/90 p-5 shadow-2xl">
                <div className="grid grid-cols-12 gap-6 items-center">
                  {/* Left: Reference Image(s) */}
                  <div className="col-span-5">
                    {selectedDrillPreview === "marching" ? (
                      <div className="grid grid-cols-2 gap-3">
                        <div className="rounded-2xl bg-slate-950/80 border border-white/10 p-2.5 flex flex-col items-center">
                          <img
                            src={leftMarchingPreviewImg}
                            alt="Left Marching reference posture"
                            className="w-full h-56 object-contain rounded-lg"
                          />
                          <span className="text-xs font-semibold text-emerald-300 mt-2">
                            Left Step
                          </span>
                        </div>
                        <div className="rounded-2xl bg-slate-950/80 border border-white/10 p-2.5 flex flex-col items-center">
                          <img
                            src={rightMarchingPreviewImg}
                            alt="Right Marching reference posture"
                            className="w-full h-56 object-contain rounded-lg"
                          />
                          <span className="text-xs font-semibold text-emerald-300 mt-2">
                            Right Step
                          </span>
                        </div>
                      </div>
                    ) : (
                      <div className="rounded-2xl bg-slate-950/80 border border-white/10 p-3 flex justify-center">
                        <img
                          src={
                            selectedDrillPreview === "salutation"
                              ? salutingPreviewImg
                              : attentionPreviewImg
                          }
                          alt={`${postureTypes[selectedDrillPreview]?.title} reference posture`}
                          className="h-64 w-auto object-contain rounded-lg"
                        />
                      </div>
                    )}
                  </div>

                  {/* Right: Briefing, Checkpoints & Proceed CTA */}
                  <div className="col-span-7 flex flex-col gap-4">
                    <div>
                      <p className="text-xs font-bold tracking-[0.16em] text-emerald-400 uppercase">
                        Drill Reference Preview
                      </p>
                      <h3 className="text-2xl font-black text-white mt-1">
                        {postureTypes[selectedDrillPreview]?.title}
                      </h3>
                      <p className="text-slate-300 text-sm mt-1">
                        {postureTypes[selectedDrillPreview]?.instructions}
                      </p>
                    </div>

                    <div>
                      <p className="text-xs font-bold tracking-wider text-slate-400 uppercase mb-2">
                        What the AI Checks
                      </p>
                      <div className="grid grid-cols-2 gap-2">
                        {postureTypes[selectedDrillPreview]?.checkpoints.map(
                          (cp) => (
                            <div
                              key={cp}
                              className="flex items-center gap-2 rounded-xl bg-slate-950/60 border border-emerald-500/20 px-3 py-2 text-xs text-emerald-200 font-medium"
                            >
                              <span className="text-emerald-400 font-bold">
                                ✓
                              </span>
                              <span>{cp}</span>
                            </div>
                          ),
                        )}
                      </div>
                    </div>

                    <p className="text-xs text-slate-400">
                      Stand 2–3 meters back so your full body (head to feet) is
                      clearly visible in the frame.
                    </p>

                    <div className="flex items-center gap-3 pt-1">
                      <button
                        type="button"
                        onClick={handleProceedToScanner}
                        className="flex-1 py-3.5 px-6 rounded-xl bg-gradient-to-r from-emerald-500 to-emerald-600 hover:from-emerald-400 hover:to-emerald-500 active:scale-[0.99] text-slate-950 font-black text-sm tracking-wide shadow-lg shadow-emerald-500/25 flex items-center justify-center gap-2 transition-all"
                      >
                        <span>Proceed to Scanner</span>
                        <svg
                          className="w-4 h-4"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth={2.5}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          viewBox="0 0 24 24"
                          aria-hidden="true"
                        >
                          <path d="M5 12h14" />
                          <path d="m12 5 7 7-7 7" />
                        </svg>
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          playButtonClick();
                          setSelectedDrillPreview(null);
                        }}
                        className="py-3.5 px-4 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-600 text-sm font-bold transition-colors"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-3xl border border-emerald-500/20 bg-gradient-to-br from-slate-900/95 via-slate-900/80 to-slate-800/85 p-5 shadow-2xl">
                <h3 className="text-center text-2xl font-black tracking-wide text-emerald-400 mb-4">
                  HOW IT WORKS
                </h3>
                <div className="grid grid-cols-3 gap-4 text-slate-100">
                  <div className="rounded-2xl border border-emerald-500/20 bg-slate-900/55 p-4">
                    <div className="text-emerald-400 text-xl font-black mb-1">
                      1. Select Drill
                    </div>
                    <p className="text-slate-300 text-sm">
                      Choose the drill you want to practice and review the
                      reference pose.
                    </p>
                  </div>
                  <div className="rounded-2xl border border-emerald-500/20 bg-slate-900/55 p-4">
                    <div className="text-emerald-400 text-xl font-black mb-1">
                      2. Position Yourself
                    </div>
                    <p className="text-slate-300 text-sm">
                      Align your full body in the frame.
                    </p>
                  </div>
                  <div className="rounded-2xl border border-emerald-500/20 bg-slate-900/55 p-4">
                    <div className="text-emerald-400 text-xl font-black mb-1">
                      3. Start Scan
                    </div>
                    <p className="text-slate-300 text-sm">
                      Get real-time feedback on your posture.
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        <>
          {/* Camera Section — locked to viewport height above BottomNavigation */}
          <div
            ref={cameraSectionRef}
            className="flex-1 min-h-0 flex items-center justify-center p-2 sm:p-4"
          >
            <div className="w-full h-full max-w-5xl flex flex-col lg:flex-row items-center justify-center gap-4 lg:gap-6 min-h-0">
              {/* Camera Viewport Card */}
              <div className="relative h-full w-full max-w-md lg:w-auto lg:aspect-[9/16] lg:max-w-[440px] bg-gradient-to-br from-slate-800/90 to-slate-900/90 backdrop-blur-xl rounded-2xl overflow-hidden shadow-2xl border border-slate-700/50 flex-shrink-0">
                {cameraError ? (
                  <div className="w-full h-full flex items-center justify-center p-8">
                  <div className="text-center max-w-sm">
                    <div className="w-20 h-20 mx-auto mb-6 bg-red-500/20 rounded-xl flex items-center justify-center border border-red-500/50">
                      <svg
                        className="w-10 h-10 text-red-400"
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                        />
                      </svg>
                    </div>
                    <h3 className="text-xl font-bold text-red-400 mb-3">
                      {cameraError.title}
                    </h3>
                    <p className="text-slate-300 text-sm mb-6">
                      {cameraError.message}
                    </p>
                    <button
                      onClick={retryCamera}
                      className="bg-gradient-to-r from-emerald-500 to-emerald-600 text-white px-6 py-3 rounded-xl font-bold hover:from-emerald-600 hover:to-emerald-700 transition-all duration-300 shadow-lg"
                    >
                      🔄 {cameraError.action}
                    </button>
                  </div>
                </div>
              ) : (
                <div
                  className="relative w-full h-full"
                  onTouchStart={handleCameraTouchStart}
                  onTouchMove={handleCameraTouchMove}
                  onTouchEnd={handleCameraTouchEnd}
                  onTouchCancel={handleCameraTouchEnd}
                  style={{ touchAction: zoomSupported ? "none" : "auto" }}
                >
                  {/* Real-time detection active indicator */}
                  {isRealTimeActive && (
                    <div
                      className={`absolute inset-0 border-4 rounded-lg pointer-events-none z-10 transition-all duration-300 ${
                        liveScore && liveScore >= 75
                          ? "border-emerald-500 shadow-lg shadow-emerald-500/40"
                          : "border-purple-500/30"
                      }`}
                    ></div>
                  )}

                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className={`w-full h-full object-cover rounded-lg ${currentCamera === "front" ? "scale-x-[-1]" : ""}`}
                  />

                  {/* Canvas overlay for dynamic keypoint rendering from dataset */}
                  <canvas
                    ref={canvasRef}
                    className={`absolute inset-0 w-full h-full object-cover rounded-lg pointer-events-none ${currentCamera === "front" ? "scale-x-[-1]" : ""}`}
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      width: "100%",
                      height: "100%",
                      zIndex: 10,
                    }}
                  />

                  {/* Body Scanning Guide Overlay */}
                  <div className="absolute inset-0 pointer-events-none">
                    {/* Subtle top & bottom gradient scrims for crisp HUD contrast */}
                    <div className="absolute top-0 inset-x-0 h-24 bg-gradient-to-b from-slate-950/80 via-slate-950/35 to-transparent z-10" />
                    <div className="absolute bottom-0 inset-x-0 h-28 bg-gradient-to-t from-slate-950/80 via-slate-950/25 to-transparent z-10" />

                    {/* Camera Switch Button - Top Right below action row */}
                    {canAttemptCameraSwitch && (
                      <button
                        onClick={switchCamera}
                        disabled={cameraLoading || isScanning}
                        className={`absolute top-16 right-3 z-20 pointer-events-auto flex items-center justify-center w-10 h-10 rounded-full backdrop-blur-md shadow-lg transition-all duration-200 border ${
                          cameraLoading || isScanning
                            ? "bg-slate-900/60 border-white/10 text-slate-500 cursor-not-allowed"
                            : "bg-slate-900/75 hover:bg-emerald-600/90 border-white/15 hover:border-emerald-400/60 text-white active:scale-95"
                        }`}
                        title={`Switch to ${currentCamera === "front" ? "back" : "front"} camera`}
                        aria-label={`Switch to ${currentCamera === "front" ? "back" : "front"} camera`}
                      >
                        <svg
                          className="w-5 h-5"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth={1.8}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          viewBox="0 0 24 24"
                          aria-hidden="true"
                        >
                          <path d="M17 2.1l4 4-4 4" />
                          <path d="M3 12.2v-2a4 4 0 0 1 4-4h12.8" />
                          <path d="M7 21.9l-4-4 4-4" />
                          <path d="M21 11.8v2a4 4 0 0 1-4 4H4.2" />
                        </svg>
                      </button>
                    )}

                    {/* Top action row: Exit | Current Drill Pill | Save Result */}
                    <div className="absolute top-3 inset-x-3 z-20 grid grid-cols-[auto_1fr_auto] items-center gap-2 pointer-events-none">
                      <button
                        onClick={handleExitToDrillSelection}
                        aria-label="Back to drill selection"
                        title="Back"
                        className="w-10 h-10 rounded-full bg-slate-900/75 hover:bg-slate-800/90 backdrop-blur-md text-white flex items-center justify-center border border-white/15 pointer-events-auto transition-all duration-200 active:scale-95 shadow-lg"
                      >
                        <svg
                          className="w-5 h-5"
                          fill="none"
                          stroke="currentColor"
                          strokeWidth={2}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          viewBox="0 0 24 24"
                          aria-hidden="true"
                        >
                          <path d="M15 18l-6-6 6-6" />
                        </svg>
                      </button>

                      <div className="justify-self-center bg-slate-900/75 backdrop-blur-md rounded-full px-3.5 py-2 border border-white/15 max-w-full shadow-lg flex items-center gap-2">
                        <span
                          className={`w-2 h-2 rounded-full shrink-0 ${
                            isRealTimeActive
                              ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]"
                              : "bg-slate-400"
                          }`}
                        />
                        <div className="text-emerald-300 text-xs font-bold tracking-wide text-center whitespace-nowrap overflow-hidden text-ellipsis">
                          {isRealTimeActive ? "LIVE • " : ""}
                          {currentPosture === "salutation" && "SALUTATION"}
                          {currentPosture === "marching" && "MARCHING"}
                          {currentPosture === "attention" && "ATTENTION"}
                        </div>
                      </div>

                      <button
                        onClick={handleManualLiveSave}
                        disabled={
                          !isRealTimeActive ||
                          liveScore === null ||
                          isSavingLiveResult ||
                          cameraLoading ||
                          !!cameraError
                        }
                        className={`text-xs font-bold px-3.5 h-10 rounded-full border backdrop-blur-md pointer-events-auto transition-all duration-200 shadow-lg flex items-center gap-1.5 ${
                          !isRealTimeActive ||
                          liveScore === null ||
                          cameraLoading ||
                          !!cameraError
                            ? "bg-slate-900/65 border-white/10 text-slate-400 cursor-not-allowed"
                            : isSavingLiveResult
                              ? "bg-emerald-600/90 border-emerald-400/70 text-white"
                              : "bg-emerald-500/90 hover:bg-emerald-400 border-emerald-300/60 text-slate-950 active:scale-95"
                        }`}
                      >
                        <span>{isSavingLiveResult ? "Saving..." : "Save"}</span>
                      </button>
                    </div>

                    {/* Bottom control dock: left feedback (mobile), center shutter, right pose % (mobile) */}
                    <div className="absolute bottom-3 inset-x-3 z-20 grid grid-cols-[1fr_auto_1fr] items-end gap-2 pointer-events-none">
                      {/* Left: Real-time posture coaching (shown on mobile; desktop uses sidebar) */}
                      <div className="lg:invisible justify-self-start pointer-events-none max-w-[44vw] sm:max-w-[36vw] min-w-[96px]">
                        {isRealTimeActive &&
                        (currentPosture === "attention" ||
                          currentPosture === "salutation" ||
                          currentPosture === "marching") &&
                        liveCorrections.length > 0 ? (
                          <div className="bg-slate-900/92 backdrop-blur-md rounded-xl border border-slate-600/50 shadow-2xl overflow-hidden">
                            <div
                              className={`px-2 py-1 text-[9px] font-black tracking-wider ${livePassed ? "bg-emerald-600/80 text-emerald-50" : "bg-red-600/70 text-red-50"}`}
                            >
                              {livePassed ? "✅ PASS" : "❌ FAIL"} — POSTURE
                            </div>
                            <div className="px-1.5 py-1 space-y-px max-h-[26dvh] overflow-y-auto">
                              {liveCorrections.map((c, i) => (
                                <div
                                  key={`${c.bodyPart}-${i}`}
                                  className={`flex items-start gap-1 rounded px-1 py-0.5 text-[9px] leading-tight ${c.status === "good" ? "text-emerald-300" : c.status === "warning" ? "text-yellow-300 bg-yellow-500/8" : c.status === "error" ? "text-orange-300 bg-orange-500/10" : "text-red-300 bg-red-500/12"}`}
                                >
                                  <span className="shrink-0 text-[10px] leading-none mt-px">
                                    {c.icon}
                                  </span>
                                  <div className="min-w-0">
                                    <span className="font-bold">
                                      {c.bodyPart}
                                    </span>
                                    <span className="mx-0.5 opacity-50">—</span>
                                    <span className="opacity-90">
                                      {c.suggestion}
                                    </span>
                                    {c.deduction > 0 && (
                                      <span className="ml-0.5 opacity-60">
                                        (-{c.deduction})
                                      </span>
                                    )}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        ) : (
                          <div className="h-1" />
                        )}
                      </div>

                      <div className="justify-self-center relative">
                        {isRealTimeActive && !cameraError && !cameraLoading && (
                          <div className="absolute -inset-2 z-10 pointer-events-none">
                            <span className="block w-20 h-20 rounded-full border-2 border-red-400/40 animate-ping"></span>
                          </div>
                        )}
                        <button
                          onClick={toggleRealTimeDetection}
                          disabled={!!cameraError || cameraLoading}
                          aria-label={
                            isRealTimeActive
                              ? "Stop live detection"
                              : "Start live detection"
                          }
                          title={
                            isRealTimeActive
                              ? "Stop live detection"
                              : "Start live detection"
                          }
                          className={`relative z-20 pointer-events-auto w-16 h-16 rounded-full transition-all duration-200 shadow-2xl border-4 flex items-center justify-center ${
                            cameraError || cameraLoading
                              ? "bg-slate-700/80 border-slate-500/60 cursor-not-allowed"
                              : isRealTimeActive
                                ? "bg-white/95 border-red-500 active:scale-95"
                                : "bg-white/95 border-white/90 active:scale-95"
                          }`}
                        >
                          <span
                            className={`block rounded-full transition-all duration-200 ${
                              cameraError || cameraLoading
                                ? "w-8 h-8 bg-slate-500"
                                : isRealTimeActive
                                  ? "w-7 h-7 bg-red-600 rounded-md"
                                  : "w-10 h-10 bg-slate-900"
                            }`}
                          ></span>
                        </button>
                      </div>

                      <div className="lg:invisible justify-self-end pointer-events-none bg-slate-900/90 backdrop-blur rounded-xl px-3 py-2 border border-purple-500/50 min-w-[74px] text-center shadow-xl">
                        <div
                          className={`text-lg font-black leading-none ${
                            liveScore === null
                              ? "text-slate-300"
                              : liveScore >= 85
                                ? "text-emerald-400"
                                : liveScore >= 75
                                  ? "text-yellow-400"
                                  : "text-red-400"
                          }`}
                        >
                          {liveScore === null ? "--" : `${liveScore}%`}
                        </div>
                        <div className="text-[10px] text-purple-300 font-bold mt-1">
                          {liveScore === null
                            ? "WAIT"
                            : liveScore >= 85
                              ? "EXCELLENT"
                              : liveScore >= 75
                                ? "GOOD"
                                : "ADJUST"}
                        </div>
                      </div>
                    </div>
                  </div>

                  {cameraLoading && (
                    <div className="absolute inset-0 bg-slate-900/80 flex items-center justify-center">
                      <div className="text-center">
                        <div className="w-16 h-16 mx-auto mb-4 border-4 border-emerald-500/20 border-t-emerald-500 rounded-full animate-spin"></div>
                        <p className="text-emerald-400 font-bold">
                          🔍 INITIALIZING {currentCamera.toUpperCase()}{" "}
                          CAMERA...
                        </p>
                        {hasBackCamera && (
                          <p className="text-emerald-300 text-xs mt-2">
                            📷 {availableCameras.length} camera
                            {availableCameras.length !== 1 ? "s" : ""} detected
                          </p>
                        )}
                      </div>
                    </div>
                  )}

                  {isScanning && (
                    <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/20 to-blue-500/20 border-4 border-emerald-500 animate-pulse">
                      <div className="absolute inset-0 flex items-center justify-center">
                        <div className="bg-slate-900/90 backdrop-blur-xl rounded-2xl p-6 border border-emerald-500/50">
                          <div className="flex items-center space-x-3">
                            <div className="w-8 h-8 border-4 border-emerald-500/20 border-t-emerald-500 rounded-full animate-spin"></div>
                            <span className="text-emerald-400 font-bold text-lg">
                              🔍 SCANNING POSTURE...
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Result Overlay */}
              {scanResult && (
                <div className="absolute inset-0 bg-gradient-to-br from-slate-900/95 to-slate-800/95 backdrop-blur-xl flex items-center justify-center z-40">
                  <div className="bg-gradient-to-br from-slate-800/90 to-slate-900/90 backdrop-blur-xl rounded-2xl p-8 mx-4 max-w-sm w-full border border-emerald-500/30 shadow-2xl shadow-emerald-500/10">
                    <div className="text-center">
                      <div
                        className={`w-24 h-24 mx-auto mb-6 rounded-xl flex items-center justify-center border-2 shadow-2xl ${
                          scanResult.success
                            ? "bg-emerald-500/20 border-emerald-500/50 shadow-emerald-500/25"
                            : "bg-red-500/20 border-red-500/50 shadow-red-500/25"
                        }`}
                      >
                        {scanResult.success ? (
                          <svg
                            className="w-12 h-12 text-emerald-400"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={3}
                              d="M5 13l4 4L19 7"
                            />
                          </svg>
                        ) : (
                          <svg
                            className="w-12 h-12 text-red-400"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={3}
                              d="M6 18L18 6M6 6l12 12"
                            />
                          </svg>
                        )}
                      </div>
                      <h3
                        className={`text-2xl font-black mb-4 ${scanResult.success ? "text-emerald-400" : "text-red-400"}`}
                      >
                        {scanResult.success
                          ? "MISSION SUCCESS!"
                          : "REQUIRES ADJUSTMENT"}
                      </h3>
                      <div className="mb-6">
                        <div className="text-4xl font-black text-white mb-1">
                          {scanResult.score}%
                        </div>
                        <div className="text-sm text-emerald-300 font-bold tracking-wider">
                          TACTICAL SCORE
                        </div>
                        {scanResult.confidence && (
                          <div className="text-xs text-slate-400 mt-1">
                            Confidence:{" "}
                            {Math.round(scanResult.confidence * 100)}%
                          </div>
                        )}
                      </div>
                      {scanResult.image && (
                        <div className="mb-5">
                          <div className="text-xs text-slate-400 font-bold mb-2">
                            📸 CAPTURED FRAME
                          </div>
                          <img
                            src={scanResult.image}
                            alt="Captured scan frame"
                            className="w-full h-56 object-contain rounded-lg border border-emerald-500/30 bg-slate-900/60"
                          />
                        </div>
                      )}
                      <p className="text-slate-300 text-sm mb-4 font-medium">
                        {scanResult.feedback}
                      </p>
                      {scanResult.recommendations &&
                        scanResult.recommendations.length > 0 && (
                          <div className="mb-6">
                            <h4 className="text-emerald-400 text-sm font-bold mb-2">
                              📋 RECOMMENDATIONS:
                            </h4>
                            <ul className="text-slate-300 text-xs space-y-1">
                              {scanResult.recommendations.map((rec, index) => (
                                <li
                                  key={index}
                                  className="flex items-start space-x-2"
                                >
                                  <span className="text-emerald-400 mt-0.5">
                                    •
                                  </span>
                                  <span>{rec}</span>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                      <button
                        onClick={resetScan}
                        className="w-full bg-gradient-to-r from-emerald-500 to-emerald-600 text-white py-4 px-4 rounded-xl font-black hover:from-emerald-600 hover:to-emerald-700 transition-all duration-300 shadow-2xl shadow-emerald-500/25"
                      >
                        🔄 RESCAN POSTURE
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Countdown Overlay */}
              {scanCountdown !== null && (
                <div className="absolute inset-0 bg-gradient-to-br from-slate-900/95 to-slate-800/95 backdrop-blur-xl flex items-center justify-center z-40">
                  <div className="bg-slate-900/90 backdrop-blur-xl rounded-2xl p-12 border border-emerald-500/50 shadow-2xl">
                    <div className="text-center">
                      <div className="text-8xl font-black text-emerald-400 mb-6 animate-pulse">
                        {scanCountdown}
                      </div>
                      <p className="text-slate-300 text-xl font-bold">
                        PREPARE FOR TACTICAL SCAN
                      </p>
                      <div className="flex items-center justify-center space-x-2 mt-3">
                        <div className="w-2 h-2 bg-emerald-400 rounded-full animate-pulse"></div>
                        <span className="text-emerald-300 text-sm font-bold">
                          SYSTEM ARMED
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
              )}
              </div>

              {/* Desktop Telemetry & Coaching Sidebar */}
              <aside className="hidden lg:flex lg:flex-col w-[360px] xl:w-[400px] h-full min-h-0 bg-slate-900/85 backdrop-blur-xl rounded-2xl border border-emerald-500/20 shadow-2xl p-5 gap-4">
                {/* Quick Drill Switcher */}
                <div className="grid grid-cols-3 gap-1.5 bg-slate-950/70 p-1 rounded-xl border border-slate-800">
                  {(["attention", "salutation", "marching"] as const).map(
                    (drillKey) => {
                      const active = currentPosture === drillKey;
                      const label =
                        drillKey === "attention"
                          ? "Attention"
                          : drillKey === "salutation"
                            ? "Salutation"
                            : "Marching";
                      return (
                        <button
                          key={drillKey}
                          onClick={() => {
                            playButtonClick();
                            setCurrentPosture(drillKey);
                            consecutiveGoodFramesRef.current = 0;
                          }}
                          className={`py-2 px-2 rounded-lg text-xs font-bold transition-all duration-200 ${
                            active
                              ? "bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/25"
                              : "text-slate-300 hover:text-white hover:bg-slate-800/80"
                          }`}
                        >
                          {label}
                        </button>
                      );
                    },
                  )}
                </div>

                {/* Live Score Card */}
                <div className="rounded-xl bg-slate-950/70 border border-slate-800 p-4">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                      Live Posture Score
                    </span>
                    <span
                      className={`text-[11px] font-black px-2.5 py-0.5 rounded-full border ${
                        !isRealTimeActive || liveScore === null
                          ? "bg-slate-800 text-slate-300 border-slate-700"
                          : livePassed
                            ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/40"
                            : "bg-red-500/15 text-red-300 border-red-500/40"
                      }`}
                    >
                      {!isRealTimeActive || liveScore === null
                        ? "READY"
                        : livePassed
                          ? "PASS"
                          : "ADJUST"}
                    </span>
                  </div>
                  <div className="flex items-baseline justify-between">
                    <div
                      className={`text-4xl font-black leading-none ${
                        liveScore === null
                          ? "text-slate-400"
                          : liveScore >= 85
                            ? "text-emerald-400"
                            : liveScore >= 75
                              ? "text-yellow-400"
                              : "text-red-400"
                      }`}
                    >
                      {liveScore === null ? "--%" : `${liveScore}%`}
                    </div>
                    <span className="text-xs font-bold text-slate-300">
                      {liveScore === null
                        ? "Press shutter to start"
                        : liveScore >= 85
                          ? "EXCELLENT"
                          : liveScore >= 75
                            ? "GOOD FORM"
                            : "NEEDS ADJUSTMENT"}
                    </span>
                  </div>
                  <div className="mt-3 h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        liveScore === null
                          ? "bg-slate-700"
                          : liveScore >= 85
                            ? "bg-emerald-400"
                            : liveScore >= 75
                              ? "bg-yellow-400"
                              : "bg-red-400"
                      }`}
                      style={{ width: `${liveScore ?? 0}%` }}
                    />
                  </div>
                </div>

                {/* Live Coaching Checklist */}
                <div className="flex-1 min-h-0 flex flex-col rounded-xl bg-slate-950/70 border border-slate-800 overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-slate-800 flex items-center justify-between">
                    <span className="text-[11px] font-bold tracking-wider text-emerald-400 uppercase">
                      Live Posture Coaching
                    </span>
                    <span className="text-[11px] text-slate-400">
                      {isRealTimeActive ? "Active" : "Standby"}
                    </span>
                  </div>
                  <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2">
                    {isRealTimeActive && liveCorrections.length > 0 ? (
                      liveCorrections.map((c, i) => (
                        <div
                          key={`sidebar-${c.bodyPart}-${i}`}
                          className={`flex items-start gap-2.5 rounded-lg px-3 py-2 text-xs leading-snug border ${
                            c.status === "good"
                              ? "bg-emerald-500/8 border-emerald-500/20 text-emerald-200"
                              : c.status === "warning"
                                ? "bg-yellow-500/10 border-yellow-500/25 text-yellow-200"
                                : c.status === "error"
                                  ? "bg-orange-500/10 border-orange-500/25 text-orange-200"
                                  : "bg-red-500/12 border-red-500/30 text-red-200"
                          }`}
                        >
                          <span className="shrink-0 text-sm leading-none mt-0.5">
                            {c.icon}
                          </span>
                          <div className="min-w-0 flex-1">
                            <div className="font-bold flex items-center justify-between gap-2">
                              <span>{c.bodyPart}</span>
                              {c.deduction > 0 && (
                                <span className="text-[10px] font-mono opacity-75">
                                  -{c.deduction}
                                </span>
                              )}
                            </div>
                            <p className="opacity-90 mt-0.5">{c.suggestion}</p>
                          </div>
                        </div>
                      ))
                    ) : (
                      <div className="h-full flex flex-col items-center justify-center text-center px-4 py-6 text-slate-400">
                        <p className="text-sm font-semibold text-slate-200 mb-1">
                          {postureTypes[currentPosture]?.title}
                        </p>
                        <p className="text-xs leading-relaxed">
                          {postureTypes[currentPosture]?.instructions}. Press
                          the shutter button to begin live skeleton tracking and
                          body-part feedback.
                        </p>
                      </div>
                    )}
                  </div>
                </div>

                {/* Sidebar Actions */}
                <div className="flex gap-2">
                  <button
                    onClick={handleManualLiveSave}
                    disabled={
                      !isRealTimeActive ||
                      liveScore === null ||
                      isSavingLiveResult ||
                      cameraLoading ||
                      !!cameraError
                    }
                    className={`flex-1 py-2.5 px-4 rounded-xl text-xs font-bold transition-all duration-200 ${
                      !isRealTimeActive ||
                      liveScore === null ||
                      cameraLoading ||
                      !!cameraError
                        ? "bg-slate-800 text-slate-400 border border-slate-700 cursor-not-allowed"
                        : "bg-emerald-500 hover:bg-emerald-400 text-slate-950 shadow-lg shadow-emerald-500/20"
                    }`}
                  >
                    {isSavingLiveResult ? "Saving..." : "Save Scan Result"}
                  </button>
                  <button
                    onClick={handleExitToDrillSelection}
                    className="py-2.5 px-3.5 rounded-xl text-xs font-bold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors"
                  >
                    Drills
                  </button>
                </div>
              </aside>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

// Calculate posture score using modular drill evaluators
function calculateScore(
  customKeypoints: CustomKeypoint[],
  ideal: IdealPoint[],
  postureType: string,
  rawMoveNetKeypoints?: RawMoveNetKeypoint[],
): PostureScoreResult {
  if (postureType === "salutation") {
    return evaluateSalutation(customKeypoints, ideal, rawMoveNetKeypoints);
  }
  if (postureType === "marching") {
    return evaluateMarching(customKeypoints, ideal, rawMoveNetKeypoints);
  }
  return evaluateAttention(customKeypoints, ideal, rawMoveNetKeypoints);
}
