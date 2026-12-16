import {
  formatAreaKm2,
  formatPercent,
  getApiBaseUrl,
  resolveBackendArtifactUrl,
} from "@/lib/api";

describe("AEGIS Frontend API Utilities", () => {
  const originalEnv = process.env.NEXT_PUBLIC_API_URL;

  afterEach(() => {
    if (originalEnv === undefined) {
      delete process.env.NEXT_PUBLIC_API_URL;
    } else {
      process.env.NEXT_PUBLIC_API_URL = originalEnv;
    }
  });

  test("resolves API base URL and backend artifact URLs cleanly", () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8000/api/v1");
    expect(resolveBackendArtifactUrl("/api/v1/runs/r1/overlay.png")).toBe(
      "http://127.0.0.1:8000/api/v1/runs/r1/overlay.png"
    );

    process.env.NEXT_PUBLIC_API_URL = "http://localhost:9000/api/v1/";
    expect(getApiBaseUrl()).toBe("http://localhost:9000/api/v1");
    expect(resolveBackendArtifactUrl("api/v1/runs/r2/download/mask")).toBe(
      "http://localhost:9000/api/v1/runs/r2/download/mask"
    );
  });

  test("formats percentages and geodesic flood areas safely", () => {
    expect(formatPercent(0.701201)).toBe("70.12%");
    expect(formatPercent(null)).toBe("N/A");
    expect(formatPercent(Number.NaN)).toBe("N/A");

    expect(formatAreaKm2(12.3456)).toBe("12.35 km2");
    expect(formatAreaKm2(undefined)).toBe("0.00 km2");
  });
});
