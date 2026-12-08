// Application mobile du projet : analyse de sentiment d'avis de films via l'API FastAPI.
import Ionicons from "@expo/vector-icons/Ionicons";
import { StatusBar } from "expo-status-bar";
import { useCallback, useEffect, useState } from "react";
import { ActivityIndicator, AppState, Pressable, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";

import { ApiError, getHealth } from "./src/api";
import { StatusBadge, type Connection } from "./src/components/StatusBadge";
import { AnalyzeScreen, type Result } from "./src/screens/AnalyzeScreen";
import { HistoryScreen } from "./src/screens/HistoryScreen";
import { SettingsScreen } from "./src/screens/SettingsScreen";
import {
  addToHistory,
  clearHistory,
  loadApiUrl,
  loadHistory,
  saveApiUrl,
  type HistoryItem,
} from "./src/storage";
import { useTheme } from "./src/theme";

type Tab = "analyze" | "history" | "settings";

const TABS: { key: Tab; label: string; icon: keyof typeof Ionicons.glyphMap }[] = [
  { key: "analyze", label: "Analyser", icon: "sparkles-outline" },
  { key: "history", label: "Historique", icon: "time-outline" },
  { key: "settings", label: "Réglages", icon: "settings-outline" },
];

const DEFAULT_MAX_CHARS = 5000; // remplacé par la valeur de /health dès que l'API répond

export default function App() {
  return (
    <SafeAreaProvider>
      <Main />
    </SafeAreaProvider>
  );
}

function Main() {
  const theme = useTheme();
  const [ready, setReady] = useState(false);
  const [tab, setTab] = useState<Tab>("analyze");
  const [apiUrl, setApiUrl] = useState("");
  const [connection, setConnection] = useState<Connection>({ state: "checking" });
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [text, setText] = useState("");
  const [result, setResult] = useState<Result | null>(null);

  // Au démarrage : adresse de l'API et historique enregistrés sur le téléphone.
  useEffect(() => {
    Promise.all([loadApiUrl(), loadHistory()]).then(([url, items]) => {
      setApiUrl(url);
      setHistory(items);
      setReady(true);
    });
  }, []);

  const checkApi = useCallback(async () => {
    if (apiUrl === "") {
      setConnection({ state: "offline", error: "Adresse de l'API non réglée." });
      return;
    }
    setConnection({ state: "checking" });
    try {
      setConnection({ state: "online", health: await getHealth(apiUrl) });
    } catch (e) {
      setConnection({ state: "offline", error: e instanceof ApiError ? e.message : String(e) });
    }
  }, [apiUrl]);

  // Vérifie l'API quand l'adresse change et quand l'application revient au premier plan.
  useEffect(() => {
    if (!ready) return;
    checkApi();
    const subscription = AppState.addEventListener("change", (state) => {
      if (state === "active") checkApi();
    });
    return () => subscription.remove();
  }, [ready, checkApi]);

  async function handleResult(next: Result) {
    setResult(next);
    setHistory(await addToHistory(history, next.text, next.prediction));
  }

  async function handleSaveUrl(url: string) {
    await saveApiUrl(url);
    setApiUrl(url);
    setTab("analyze");
  }

  async function handleClearHistory() {
    await clearHistory();
    setHistory([]);
  }

  const maxChars =
    connection.state === "online" ? connection.health.max_chars : DEFAULT_MAX_CHARS;

  return (
    <SafeAreaView style={[styles.root, { backgroundColor: theme.bg }]} edges={["top", "left", "right"]}>
      <StatusBar style="auto" />
      <View style={styles.topbar}>
        <View style={styles.brand}>
          <View style={[styles.logo, { backgroundColor: theme.accent }]}>
            <Ionicons name="film-outline" size={18} color={theme.onAccent} />
          </View>
          <Text style={[styles.brandName, { color: theme.text }]} numberOfLines={1}>
            Sentiment Allociné
          </Text>
        </View>
        <StatusBadge connection={connection} onPress={checkApi} />
      </View>

      <View style={styles.flex}>
        {!ready ? (
          <ActivityIndicator style={styles.flex} color={theme.accent} />
        ) : tab === "analyze" ? (
          <AnalyzeScreen
            apiUrl={apiUrl}
            maxChars={maxChars}
            text={text}
            onChangeText={setText}
            result={result}
            onResult={handleResult}
            onOpenSettings={() => setTab("settings")}
          />
        ) : tab === "history" ? (
          <HistoryScreen
            history={history}
            onReuse={(item) => {
              setText(item.text);
              setResult({ text: item.text, prediction: item });
              setTab("analyze");
            }}
            onClear={handleClearHistory}
          />
        ) : (
          <SettingsScreen apiUrl={apiUrl} onSave={handleSaveUrl} />
        )}
      </View>

      <SafeAreaView edges={["bottom"]} style={[styles.tabbar, { backgroundColor: theme.surface, borderTopColor: theme.border }]}>
        {TABS.map((item) => {
          const active = item.key === tab;
          const color = active ? theme.accent : theme.muted;
          return (
            <Pressable
              key={item.key}
              onPress={() => setTab(item.key)}
              style={styles.tab}
              accessibilityRole="tab"
              accessibilityState={{ selected: active }}
            >
              <Ionicons name={item.icon} size={22} color={color} />
              <Text style={[styles.tabLabel, { color, fontWeight: active ? "700" : "500" }]}>
                {item.label}
              </Text>
            </Pressable>
          );
        })}
      </SafeAreaView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  flex: { flex: 1 },
  topbar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  brand: { flexDirection: "row", alignItems: "center", gap: 10, flexShrink: 1 },
  logo: { width: 34, height: 34, borderRadius: 10, alignItems: "center", justifyContent: "center" },
  brandName: { fontSize: 17, fontWeight: "800", flexShrink: 1 },
  tabbar: { flexDirection: "row", borderTopWidth: 1 },
  tab: { flex: 1, alignItems: "center", gap: 3, paddingTop: 8, paddingBottom: 6 },
  tabLabel: { fontSize: 12 },
});
