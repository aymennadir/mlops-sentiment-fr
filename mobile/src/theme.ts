// Couleurs de l'application : les mêmes que l'interface web de l'API (src/api/static/style.css).
import { useColorScheme } from "react-native";

export type Theme = {
  bg: string;
  surface: string;
  border: string;
  text: string;
  muted: string;
  accent: string;
  onAccent: string;
  pos: string;
  neg: string;
  neutral: string;
  input: string;
};

const light: Theme = {
  bg: "#f4f6fb",
  surface: "#ffffff",
  border: "rgba(15, 23, 42, 0.09)",
  text: "#0f172a",
  muted: "#5b6475",
  accent: "#2563eb",
  onAccent: "#ffffff",
  pos: "#059669",
  neg: "#dc2626",
  neutral: "#cbd2dc",
  input: "#eef1f6",
};

const dark: Theme = {
  bg: "#0b0d12",
  surface: "#171a22",
  border: "rgba(255, 255, 255, 0.09)",
  text: "#eef1f6",
  muted: "#9aa3b2",
  accent: "#60a5fa",
  onAccent: "#0b0d12",
  pos: "#34d399",
  neg: "#fb7185",
  neutral: "#3a4150",
  input: "#11141b",
};

/** Thème clair ou sombre, selon le réglage du téléphone. */
export function useTheme(): Theme {
  return useColorScheme() === "dark" ? dark : light;
}
