import { describe, it, expect } from "vitest";
import { evaluateAttention } from "./attentionDrill";
import { evaluateSalutation } from "./salutingDrill";
import { evaluateMarching } from "./marchingDrill";
import {
  IDEAL_KEYPOINTS,
  IDEAL_MARCHING_LEFT,
  IDEAL_MARCHING_RIGHT,
} from "../config/idealKeypoints";
import type { CustomKeypoint } from "./types";

const cloneKeypoints = (points: CustomKeypoint[]): CustomKeypoint[] =>
  points.map((p) => ({ ...p }));

describe("Drill Scoring Evaluators", () => {
  describe("evaluateAttention", () => {
    it("returns score 0 and passed false when keypoints are empty", () => {
      const result = evaluateAttention([], IDEAL_KEYPOINTS.attention);
      expect(result.score).toBe(0);
      expect(result.passed).toBe(false);
    });

    it("returns score 0 when all keypoints have low confidence", () => {
      const lowConf = cloneKeypoints(IDEAL_KEYPOINTS.attention).map((p) => ({
        ...p,
        confidence: 0.1,
      }));
      const result = evaluateAttention(lowConf, IDEAL_KEYPOINTS.attention);
      expect(result.score).toBe(0);
      expect(result.passed).toBe(false);
    });

    it("passes with a high score for ideal attention posture", () => {
      const result = evaluateAttention(
        cloneKeypoints(IDEAL_KEYPOINTS.attention),
        IDEAL_KEYPOINTS.attention,
      );
      expect(result.passed).toBe(true);
      expect(result.score).toBeGreaterThanOrEqual(75);
    });

    it("penalizes saluting posture when evaluated as attention", () => {
      const attentionResult = evaluateAttention(
        cloneKeypoints(IDEAL_KEYPOINTS.attention),
        IDEAL_KEYPOINTS.attention,
      );
      const wrongPoseResult = evaluateAttention(
        cloneKeypoints(IDEAL_KEYPOINTS.salutation),
        IDEAL_KEYPOINTS.attention,
      );
      expect(wrongPoseResult.score).toBeLessThan(attentionResult.score);
    });
  });

  describe("evaluateSalutation", () => {
    it("returns score 0 and passed false when keypoints are empty", () => {
      const result = evaluateSalutation([], IDEAL_KEYPOINTS.salutation);
      expect(result.score).toBe(0);
      expect(result.passed).toBe(false);
    });

    it("passes with a high score for ideal salutation posture", () => {
      const result = evaluateSalutation(
        cloneKeypoints(IDEAL_KEYPOINTS.salutation),
        IDEAL_KEYPOINTS.salutation,
      );
      expect(result.passed).toBe(true);
      expect(result.score).toBeGreaterThanOrEqual(75);
    });

    it("fails when standing at attention instead of saluting", () => {
      const result = evaluateSalutation(
        cloneKeypoints(IDEAL_KEYPOINTS.attention),
        IDEAL_KEYPOINTS.salutation,
      );
      expect(result.passed).toBe(false);
      expect(result.score).toBeLessThan(75);
    });
  });

  describe("evaluateMarching", () => {
    it("returns score 0 and passed false when keypoints are empty", () => {
      const result = evaluateMarching([], IDEAL_MARCHING_LEFT);
      expect(result.score).toBe(0);
      expect(result.passed).toBe(false);
    });

    it("passes for ideal left-leg-raised marching posture", () => {
      const result = evaluateMarching(
        cloneKeypoints(IDEAL_MARCHING_LEFT),
        IDEAL_MARCHING_LEFT,
      );
      expect(result.passed).toBe(true);
      expect(result.score).toBeGreaterThanOrEqual(75);
    });

    it("passes for ideal right-leg-raised marching posture", () => {
      const result = evaluateMarching(
        cloneKeypoints(IDEAL_MARCHING_RIGHT),
        IDEAL_MARCHING_RIGHT,
      );
      expect(result.passed).toBe(true);
      expect(result.score).toBeGreaterThanOrEqual(75);
    });

    it("fails when standing flat-footed at attention instead of marching", () => {
      const result = evaluateMarching(
        cloneKeypoints(IDEAL_KEYPOINTS.attention),
        IDEAL_MARCHING_LEFT,
      );
      expect(result.passed).toBe(false);
      expect(result.score).toBeLessThan(75);
    });
  });
});
