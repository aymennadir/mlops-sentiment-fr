// Historique des analyses, gardé sur le téléphone.
import Ionicons from "@expo/vector-icons/Ionicons";
import { Alert, FlatList, Pressable, StyleSheet, Text, View } from "react-native";

import type { HistoryItem } from "../storage";
import { useTheme } from "../theme";
import { labelText, percent } from "../verdict";

type Props = {
  history: HistoryItem[];
  onReuse: (item: HistoryItem) => void;
  onClear: () => void;
};

const DATE_FORMAT = new Intl.DateTimeFormat("fr-FR", {
  day: "2-digit",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});

export function HistoryScreen({ history, onReuse, onClear }: Props) {
  const theme = useTheme();

  function confirmClear() {
    Alert.alert("Vider l'historique ?", "Les analyses enregistrées sur ce téléphone seront effacées.", [
      { text: "Annuler", style: "cancel" },
      { text: "Vider", style: "destructive", onPress: onClear },
    ]);
  }

  return (
    <FlatList
      data={history}
      keyExtractor={(item) => item.id}
      contentContainerStyle={styles.content}
      ListHeaderComponent={
        <View style={styles.header}>
          <View style={styles.flex}>
            <Text style={[styles.title, { color: theme.text }]}>Historique</Text>
            <Text style={[styles.subtitle, { color: theme.muted }]}>
              {history.length === 0
                ? "Aucune analyse pour l'instant."
                : `${history.length} analyse${history.length > 1 ? "s" : ""} · toucher pour réutiliser`}
            </Text>
          </View>
          {history.length > 0 && (
            <Pressable onPress={confirmClear} accessibilityLabel="Vider l'historique" hitSlop={10}>
              <Ionicons name="trash-outline" size={22} color={theme.muted} />
            </Pressable>
          )}
        </View>
      }
      renderItem={({ item }) => {
        const color = item.label === "positif" ? theme.pos : theme.neg;
        return (
          <Pressable
            onPress={() => onReuse(item)}
            style={({ pressed }) => [
              styles.item,
              { backgroundColor: theme.surface, borderColor: theme.border, opacity: pressed ? 0.8 : 1 },
            ]}
            accessibilityLabel={`${labelText(item.label)}, ${percent(item.score)} : ${item.text}`}
          >
            <Ionicons
              name={item.label === "positif" ? "happy-outline" : "sad-outline"}
              size={26}
              color={color}
            />
            <View style={styles.flex}>
              <Text style={[styles.itemText, { color: theme.text }]} numberOfLines={2}>
                {item.text}
              </Text>
              <Text style={[styles.itemMeta, { color: theme.muted }]}>
                <Text style={{ color, fontWeight: "700" }}>
                  {labelText(item.label)} {percent(item.score)}
                </Text>
                {`  ·  ${DATE_FORMAT.format(new Date(item.date))}  ·  v${item.model_version}`}
              </Text>
            </View>
          </Pressable>
        );
      }}
    />
  );
}

const styles = StyleSheet.create({
  flex: { flex: 1 },
  content: { padding: 16, gap: 10, paddingBottom: 32 },
  header: { flexDirection: "row", alignItems: "center", marginBottom: 4 },
  title: { fontSize: 26, fontWeight: "800" },
  subtitle: { fontSize: 14, marginTop: 2 },
  item: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    borderWidth: 1,
    borderRadius: 16,
    padding: 14,
  },
  itemText: { fontSize: 15, lineHeight: 20 },
  itemMeta: { fontSize: 12, marginTop: 4 },
});
