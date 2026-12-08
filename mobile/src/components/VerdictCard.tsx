// Carte du résultat : sentiment, confiance, jauge négatif -> positif.
import Ionicons from "@expo/vector-icons/Ionicons";
import { StyleSheet, Text, View } from "react-native";

import type { Prediction } from "../api";
import { useTheme } from "../theme";
import {
  confidenceMessage,
  duration,
  labelText,
  percent,
  positiveProbability,
  quoted,
} from "../verdict";

type Props = { prediction: Prediction; text: string };

export function VerdictCard({ prediction, text }: Props) {
  const theme = useTheme();
  const color = prediction.label === "positif" ? theme.pos : theme.neg;
  const position = positiveProbability(prediction); // place du curseur sur la jauge

  return (
    <View
      style={[styles.card, { backgroundColor: theme.surface, borderColor: theme.border }]}
      accessible
      accessibilityLabel={`Verdict : ${labelText(prediction.label)}, confiance ${percent(prediction.score)}`}
    >
      <View style={styles.head}>
        <View style={[styles.ring, { borderColor: color }]}>
          <Text style={[styles.ringValue, { color: theme.text }]}>{percent(prediction.score)}</Text>
          <Text style={[styles.ringLabel, { color: theme.muted }]}>confiance</Text>
        </View>
        <View style={styles.headText}>
          <View style={styles.labelRow}>
            <Ionicons
              name={prediction.label === "positif" ? "happy-outline" : "sad-outline"}
              size={26}
              color={color}
            />
            <Text style={[styles.label, { color }]}>{labelText(prediction.label)}</Text>
          </View>
          <Text style={[styles.message, { color: theme.muted }]}>
            {confidenceMessage(prediction.score)}
          </Text>
        </View>
      </View>

      <View style={styles.gauge}>
        <View style={[styles.track, { backgroundColor: theme.neutral }]}>
          <View style={[styles.half, { backgroundColor: theme.neg, opacity: 0.55 }]} />
          <View style={[styles.half, { backgroundColor: theme.pos, opacity: 0.55 }]} />
        </View>
        <View
          style={[
            styles.marker,
            { left: `${position * 100}%`, borderColor: color, backgroundColor: theme.surface },
          ]}
        />
      </View>
      <View style={styles.scale}>
        <Text style={[styles.scaleText, { color: theme.muted }]}>Négatif</Text>
        <Text style={[styles.scaleText, { color: theme.muted }]}>Incertain</Text>
        <Text style={[styles.scaleText, { color: theme.muted }]}>Positif</Text>
      </View>

      <View style={[styles.quote, { backgroundColor: theme.input, borderLeftColor: color }]}>
        <Text style={[styles.quoteText, { color: theme.text }]} numberOfLines={6}>
          {quoted(text)}
        </Text>
      </View>

      <View style={styles.meta}>
        <Meta icon="timer-outline" text={duration(prediction.latency_ms)} />
        <Meta icon="cube-outline" text={`${prediction.model_type} · v${prediction.model_version}`} />
      </View>
    </View>
  );
}

function Meta({ icon, text }: { icon: keyof typeof Ionicons.glyphMap; text: string }) {
  const theme = useTheme();
  return (
    <View style={[styles.chip, { borderColor: theme.border, backgroundColor: theme.input }]}>
      <Ionicons name={icon} size={14} color={theme.muted} />
      <Text style={[styles.chipText, { color: theme.muted }]}>{text}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: { borderRadius: 22, borderWidth: 1, padding: 18, gap: 14 },
  head: { flexDirection: "row", alignItems: "center", gap: 16 },
  ring: {
    width: 96,
    height: 96,
    borderRadius: 48,
    borderWidth: 8,
    alignItems: "center",
    justifyContent: "center",
  },
  ringValue: { fontSize: 22, fontWeight: "800" },
  ringLabel: { fontSize: 11 },
  headText: { flex: 1, gap: 6 },
  labelRow: { flexDirection: "row", alignItems: "center", gap: 8 },
  label: { fontSize: 26, fontWeight: "800" },
  message: { fontSize: 14 },
  gauge: { height: 22, justifyContent: "center", marginHorizontal: 9 },
  track: { height: 8, borderRadius: 4, flexDirection: "row", overflow: "hidden" },
  half: { flex: 1 },
  marker: {
    position: "absolute",
    width: 18,
    height: 18,
    borderRadius: 9,
    borderWidth: 4,
    marginLeft: -9,
  },
  scale: { flexDirection: "row", justifyContent: "space-between", marginTop: -6 },
  scaleText: { fontSize: 12 },
  quote: { borderLeftWidth: 4, borderRadius: 12, padding: 12 },
  quoteText: { fontSize: 14, lineHeight: 20 },
  meta: { flexDirection: "row", gap: 8, flexWrap: "wrap" },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    borderWidth: 1,
    borderRadius: 999,
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  chipText: { fontSize: 12 },
});
