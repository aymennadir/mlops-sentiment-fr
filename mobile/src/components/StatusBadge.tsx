// Pastille d'état de l'API, en haut de l'écran : en ligne (avec la version servie) ou non.
import { Pressable, StyleSheet, Text, View } from "react-native";

import type { Health } from "../api";
import { useTheme } from "../theme";

export type Connection =
  | { state: "checking" }
  | { state: "online"; health: Health }
  | { state: "offline"; error: string };

type Props = { connection: Connection; onPress: () => void };

export function StatusBadge({ connection, onPress }: Props) {
  const theme = useTheme();
  let color = theme.muted;
  let text = "Connexion…";
  if (connection.state === "online") {
    const ok = connection.health.status === "ok";
    color = ok ? theme.pos : theme.neg;
    text = ok ? `En ligne · v${connection.health.model_version}` : "Modèle indisponible";
  } else if (connection.state === "offline") {
    color = theme.neg;
    text = "Hors ligne";
  }

  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={`État de l'API : ${text}. Toucher pour vérifier à nouveau.`}
      style={[styles.badge, { borderColor: theme.border, backgroundColor: theme.surface }]}
    >
      <View style={[styles.dot, { backgroundColor: color }]} />
      <Text style={[styles.text, { color: theme.text }]} numberOfLines={1}>
        {text}
      </Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  badge: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    borderWidth: 1,
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 7,
    flexShrink: 1,
  },
  dot: { width: 9, height: 9, borderRadius: 5 },
  text: { fontSize: 13, fontWeight: "600", flexShrink: 1 },
});
