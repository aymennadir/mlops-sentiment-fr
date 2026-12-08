// Ce que l'application garde sur le téléphone : l'adresse de l'API et l'historique des analyses.
import AsyncStorage from "@react-native-async-storage/async-storage";

import type { Prediction } from "./api";

export type HistoryItem = Prediction & {
  id: string;
  text: string;
  date: string; // ISO
};

const API_URL_KEY = "apiUrl";
const HISTORY_KEY = "history";
const HISTORY_MAX = 50; // les plus anciennes analyses sont oubliées au-delà

/** Adresse par défaut : variable EXPO_PUBLIC_API_URL du fichier mobile/.env (voir .env.example). */
export const DEFAULT_API_URL = process.env.EXPO_PUBLIC_API_URL ?? "";

export async function loadApiUrl(): Promise<string> {
  try {
    return (await AsyncStorage.getItem(API_URL_KEY)) ?? DEFAULT_API_URL;
  } catch {
    return DEFAULT_API_URL;
  }
}

export async function saveApiUrl(url: string): Promise<void> {
  await AsyncStorage.setItem(API_URL_KEY, url.trim());
}

export async function loadHistory(): Promise<HistoryItem[]> {
  try {
    const raw = await AsyncStorage.getItem(HISTORY_KEY);
    return raw ? (JSON.parse(raw) as HistoryItem[]) : [];
  } catch {
    return [];
  }
}

/** Ajoute une analyse en tête de l'historique ; renvoie le nouvel historique. */
export async function addToHistory(
  history: HistoryItem[],
  text: string,
  prediction: Prediction
): Promise<HistoryItem[]> {
  const item: HistoryItem = {
    ...prediction,
    id: `${Date.now()}`,
    text,
    date: new Date().toISOString(),
  };
  const next = [item, ...history].slice(0, HISTORY_MAX);
  try {
    await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(next));
  } catch {
    // l'historique reste en mémoire pour cette session
  }
  return next;
}

export async function clearHistory(): Promise<void> {
  await AsyncStorage.removeItem(HISTORY_KEY);
}
