// Réglages : adresse de l'API et test de connexion.
import Ionicons from "@expo/vector-icons/Ionicons";
import { useState } from "react";
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from "react-native";

import { ApiError, getHealth, type Health } from "../api";
import { DEFAULT_API_URL } from "../storage";
import { useTheme } from "../theme";
import { formatNumber, quoted } from "../verdict";

type Props = {
  apiUrl: string;
  onSave: (url: string) => void;
};

export function SettingsScreen({ apiUrl, onSave }: Props) {
  const theme = useTheme();
  const [url, setUrl] = useState(apiUrl);
  const [testing, setTesting] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState<string | null>(null);
  const changed = url.trim() !== apiUrl;

  async function test() {
    setTesting(true);
    setHealth(null);
    setError(null);
    try {
      setHealth(await getHealth(url));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Erreur inattendue.");
    } finally {
      setTesting(false);
    }
  }

  return (
    <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
      <Text style={[styles.title, { color: theme.text }]}>Réglages</Text>

      <Text style={[styles.label, { color: theme.text }]}>Adresse de l'API</Text>
      <TextInput
        value={url}
        onChangeText={setUrl}
        placeholder="http://192.168.1.20:8000"
        placeholderTextColor={theme.muted}
        autoCapitalize="none"
        autoCorrect={false}
        keyboardType="url"
        style={[styles.input, { color: theme.text, backgroundColor: theme.surface, borderColor: theme.border }]}
        accessibilityLabel="Adresse de l'API"
      />

      <View style={styles.row}>
        <Pressable
          onPress={test}
          disabled={testing || url.trim() === ""}
          style={[styles.button, styles.secondary, { borderColor: theme.accent }]}
        >
          {testing ? (
            <ActivityIndicator color={theme.accent} />
          ) : (
            <Ionicons name="pulse-outline" size={18} color={theme.accent} />
          )}
          <Text style={[styles.buttonText, { color: theme.accent }]}>Tester</Text>
        </Pressable>
        <Pressable
          onPress={() => onSave(url.trim())}
          disabled={!changed}
          style={[styles.button, { backgroundColor: theme.accent, opacity: changed ? 1 : 0.45 }]}
        >
          <Ionicons name="checkmark" size={18} color={theme.onAccent} />
          <Text style={[styles.buttonText, { color: theme.onAccent }]}>Enregistrer</Text>
        </Pressable>
      </View>

      {DEFAULT_API_URL !== "" && url.trim() !== DEFAULT_API_URL && (
        <Pressable onPress={() => setUrl(DEFAULT_API_URL)} hitSlop={8}>
          <Text style={[styles.link, { color: theme.accent }]}>
            Revenir à l'adresse par défaut ({DEFAULT_API_URL})
          </Text>
        </Pressable>
      )}

      {error && (
        <View style={[styles.box, { borderColor: theme.neg, backgroundColor: theme.surface }]}>
          <Text style={[styles.boxText, { color: theme.text }]}>{error}</Text>
        </View>
      )}

      {health && (
        <View style={[styles.box, { borderColor: health.status === "ok" ? theme.pos : theme.neg, backgroundColor: theme.surface }]}>
          <Line label="État" value={health.status === "ok" ? "en ligne" : "modèle indisponible"} />
          <Line label="Modèle" value={`${health.model_name} @${health.model_alias}`} />
          <Line label="Version" value={health.model_version ? `v${health.model_version} (${health.model_type})` : "—"} />
          <Line
            label="F1 sur le test"
            value={health.model_test_f1 != null ? health.model_test_f1.toFixed(3).replace(".", ",") : "—"}
          />
          <Line label="Longueur max." value={`${formatNumber(health.max_chars)} caractères`} />
          {health.error && <Line label="Erreur" value={health.error} />}
        </View>
      )}

      <View style={[styles.help, { backgroundColor: theme.surface, borderColor: theme.border }]}>
        <Text style={[styles.helpTitle, { color: theme.text }]}>Trouver l'adresse</Text>
        <Text style={[styles.helpText, { color: theme.muted }]}>
          1. Sur l'ordinateur, lancer l'API (make up, ou docker compose up -d).{"\n"}
          2. Dans un terminal : ipconfig, puis noter l'{quoted("Adresse IPv4")} du Wi-Fi.{"\n"}
          3. Ici : http://cette-adresse:8000{"\n"}
          4. Le téléphone et l'ordinateur doivent être sur le même Wi-Fi, et le pare-feu doit
          autoriser le port 8000.
        </Text>
      </View>
    </ScrollView>
  );
}

function Line({ label, value }: { label: string; value: string }) {
  const theme = useTheme();
  return (
    <View style={styles.line}>
      <Text style={[styles.lineLabel, { color: theme.muted }]}>{label}</Text>
      <Text style={[styles.lineValue, { color: theme.text }]}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  content: { padding: 16, gap: 12, paddingBottom: 32 },
  title: { fontSize: 26, fontWeight: "800", marginBottom: 4 },
  label: { fontSize: 14, fontWeight: "700" },
  input: { borderWidth: 1, borderRadius: 14, paddingHorizontal: 14, paddingVertical: 12, fontSize: 16 },
  row: { flexDirection: "row", gap: 10 },
  button: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    borderRadius: 14,
    paddingVertical: 13,
  },
  secondary: { borderWidth: 1.5 },
  buttonText: { fontSize: 15, fontWeight: "700" },
  link: { fontSize: 13, fontWeight: "600" },
  box: { borderWidth: 1, borderRadius: 14, padding: 14, gap: 8 },
  boxText: { fontSize: 14, lineHeight: 19 },
  line: { flexDirection: "row", justifyContent: "space-between", gap: 12 },
  lineLabel: { fontSize: 14 },
  lineValue: { fontSize: 14, fontWeight: "600", flexShrink: 1, textAlign: "right" },
  help: { borderWidth: 1, borderRadius: 14, padding: 14, gap: 6, marginTop: 8 },
  helpTitle: { fontSize: 15, fontWeight: "700" },
  helpText: { fontSize: 13, lineHeight: 20 },
});
