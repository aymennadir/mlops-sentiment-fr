// Écran principal : saisir un avis, l'envoyer à l'API, afficher le verdict.
import Ionicons from "@expo/vector-icons/Ionicons";
import { useEffect, useRef, useState, type ComponentRef } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";

import { ApiError, predict, type Prediction } from "../api";
import { VerdictCard } from "../components/VerdictCard";
import { useTheme } from "../theme";
import { formatNumber } from "../verdict";

const EXAMPLES = [
  {
    title: "Enthousiaste",
    text: "Un film magnifique, les acteurs sont bouleversants et la mise en scène est d'une grande finesse.",
  },
  {
    title: "Déçu",
    text: "Scénario creux, dialogues ridicules : j'ai regardé ma montre pendant deux heures.",
  },
  {
    title: "Nuancé",
    text: "De belles images et une bonne première heure, mais la suite s'essouffle et la fin m'a laissé sur ma faim.",
  },
];

export type Result = { text: string; prediction: Prediction };

type Props = {
  apiUrl: string;
  maxChars: number;
  text: string;
  onChangeText: (text: string) => void;
  result: Result | null;
  onResult: (result: Result) => void;
  onOpenSettings: () => void;
};

export function AnalyzeScreen({
  apiUrl,
  maxChars,
  text,
  onChangeText,
  result,
  onResult,
  onOpenSettings,
}: Props) {
  const theme = useTheme();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scroll = useRef<ComponentRef<typeof ScrollView>>(null);
  const trimmed = text.trim();

  // Nouveau verdict : il s'affiche en bas de l'écran, on fait défiler jusqu'à lui.
  useEffect(() => {
    if (!result) return;
    const timer = setTimeout(() => scroll.current?.scrollToEnd({ animated: true }), 100);
    return () => clearTimeout(timer);
  }, [result]);
  const tooLong = text.length > maxChars;
  const canSend = trimmed.length > 0 && !tooLong && !loading && apiUrl !== "";

  async function analyze() {
    if (!canSend) return;
    setLoading(true);
    setError(null);
    try {
      onResult({ text: trimmed, prediction: await predict(apiUrl, trimmed) });
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Erreur inattendue.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <KeyboardAvoidingView
      style={styles.flex}
      behavior={Platform.OS === "ios" ? "padding" : undefined}
    >
      <ScrollView
        ref={scroll}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={[styles.title, { color: theme.text }]}>Analyser un avis</Text>
        <Text style={[styles.subtitle, { color: theme.muted }]}>
          Écrivez une critique de film en français : le modèle dit si elle est positive ou
          négative.
        </Text>

        {apiUrl === "" && (
          <Pressable
            onPress={onOpenSettings}
            style={[styles.notice, { borderColor: theme.neg, backgroundColor: theme.surface }]}
          >
            <Ionicons name="settings-outline" size={18} color={theme.neg} />
            <Text style={[styles.noticeText, { color: theme.text }]}>
              Adresse de l'API non réglée : toucher ici pour l'indiquer.
            </Text>
          </Pressable>
        )}

        <View style={[styles.inputBox, { backgroundColor: theme.surface, borderColor: theme.border }]}>
          <TextInput
            value={text}
            onChangeText={onChangeText}
            placeholder="Ex. : un scénario captivant, des acteurs remarquables…"
            placeholderTextColor={theme.muted}
            multiline
            textAlignVertical="top"
            style={[styles.input, { color: theme.text }]}
            accessibilityLabel="Avis à analyser"
          />
          <View style={styles.inputFooter}>
            <Text style={[styles.counter, { color: tooLong ? theme.neg : theme.muted }]}>
              {formatNumber(text.length)} / {formatNumber(maxChars)}
            </Text>
            {text.length > 0 && (
              <Pressable onPress={() => onChangeText("")} accessibilityLabel="Effacer le texte" hitSlop={10}>
                <Text style={[styles.clear, { color: theme.accent }]}>Effacer</Text>
              </Pressable>
            )}
          </View>
        </View>

        <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.examples}>
          {EXAMPLES.map((example) => (
            <Pressable
              key={example.title}
              onPress={() => onChangeText(example.text)}
              style={[styles.example, { borderColor: theme.border, backgroundColor: theme.surface }]}
              accessibilityLabel={`Exemple ${example.title}`}
            >
              <Text style={[styles.exampleText, { color: theme.text }]}>{example.title}</Text>
            </Pressable>
          ))}
        </ScrollView>

        <Pressable
          onPress={analyze}
          disabled={!canSend}
          accessibilityRole="button"
          style={({ pressed }) => [
            styles.button,
            { backgroundColor: theme.accent, opacity: !canSend ? 0.45 : pressed ? 0.85 : 1 },
          ]}
        >
          {loading ? (
            <ActivityIndicator color={theme.onAccent} />
          ) : (
            <Ionicons name="sparkles" size={18} color={theme.onAccent} />
          )}
          <Text style={[styles.buttonText, { color: theme.onAccent }]}>
            {loading ? "Analyse en cours…" : "Analyser"}
          </Text>
        </Pressable>

        {error && (
          <View style={[styles.notice, { borderColor: theme.neg, backgroundColor: theme.surface }]}>
            <Ionicons name="alert-circle-outline" size={18} color={theme.neg} />
            <Text style={[styles.noticeText, { color: theme.text }]}>{error}</Text>
          </View>
        )}

        {result && <VerdictCard prediction={result.prediction} text={result.text} />}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  content: { padding: 16, gap: 14, paddingBottom: 32 },
  title: { fontSize: 26, fontWeight: "800" },
  subtitle: { fontSize: 15, lineHeight: 21, marginTop: -6 },
  inputBox: { borderWidth: 1, borderRadius: 18, padding: 12 },
  input: { minHeight: 130, fontSize: 16, lineHeight: 22 },
  inputFooter: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  counter: { fontSize: 12 },
  clear: { fontSize: 13, fontWeight: "600" },
  examples: { gap: 8 },
  example: { borderWidth: 1, borderRadius: 999, paddingHorizontal: 14, paddingVertical: 8 },
  exampleText: { fontSize: 13, fontWeight: "600" },
  button: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 8,
    borderRadius: 16,
    paddingVertical: 15,
  },
  buttonText: { fontSize: 16, fontWeight: "700" },
  notice: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    borderWidth: 1,
    borderRadius: 14,
    padding: 12,
  },
  noticeText: { flex: 1, fontSize: 14, lineHeight: 19 },
});
