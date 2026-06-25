import { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Search, Loader2, Database, Type, Brain, BarChart3 } from "lucide-react";

type Hit = { doc_id: string; title: string; text: string; score: number };
type Resp = { ok: boolean; results?: Hit[]; error?: string };

const SAMPLES = [
  "What is the biggest planet?",
  "Which planet has the most famous rings?",
  "Why is Venus so hot?",
  "Which planet rotates on its side?",
];

function Blobs() {
  return (
    <div className="pointer-events-none fixed inset-0 overflow-hidden">
      <div className="absolute -top-44 -left-40 h-[34rem] w-[34rem] rounded-full bg-cyan-600/18 blur-3xl animate-float" />
      <div className="absolute bottom-0 -right-40 h-[30rem] w-[30rem] rounded-full bg-blue-500/15 blur-3xl animate-float [animation-delay:-6s]" />
    </div>
  );
}

export default function App() {
  const [q, setQ] = useState("What is the biggest planet?");
  const [retriever, setRetriever] = useState<"lexical" | "semantic">("lexical");
  const [resp, setResp] = useState<Resp | null>(null);
  const [loading, setLoading] = useState(false);
  const [info, setInfo] = useState<any>(null);
  const [recall, setRecall] = useState<Record<string, number> | null>(null);

  useEffect(() => {
    fetch("/api/info").then((r) => r.json()).then(setInfo).catch(() => {});
    fetch("/api/recall").then((r) => r.json()).then(setRecall).catch(() => {});
  }, []);

  async function run(query?: string, ret?: string) {
    const text = (query ?? q).trim();
    if (!text) return;
    setQ(text);
    setLoading(true);
    try {
      const r = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, retriever: ret ?? retriever, k: 5 }),
      });
      setResp(await r.json());
    } finally {
      setLoading(false);
    }
  }

  function pick(r: "lexical" | "semantic") {
    setRetriever(r);
    if (resp) run(q, r);
  }

  return (
    <div className="relative min-h-screen text-slate-200">
      <Blobs />
      <div className="relative mx-auto max-w-3xl px-5 py-14">
        <motion.header
          initial={{ opacity: 0, y: -16 }}
          animate={{ opacity: 1, y: 0 }}
          className="mb-8 text-center"
        >
          <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/5 px-4 py-1.5 text-xs text-slate-300 backdrop-blur">
            <Database size={14} className="text-cyan-300" />
            {info ? `${info.documents} docs · ${info.chunks} chunks` : "RAG retrieval"}
          </div>
          <h1 className="text-5xl font-extrabold tracking-tight text-white sm:text-6xl">
            RAG{" "}
            <span className="bg-gradient-to-r from-cyan-400 via-sky-300 to-blue-400 bg-clip-text text-transparent">
              Search
            </span>
          </h1>
          <p className="mx-auto mt-4 max-w-lg text-slate-400">
            Flip between lexical and semantic retrieval and watch the results — and
            the recall — change.
          </p>
        </motion.header>

        {/* Recall comparison */}
        {recall && (
          <div className="mb-5 flex items-center justify-center gap-4 text-sm">
            <span className="flex items-center gap-1.5 text-slate-400">
              <BarChart3 size={15} /> Recall@3:
            </span>
            <span className="rounded-lg bg-white/5 px-3 py-1">
              lexical <b className="text-slate-200">{(recall.lexical * 100).toFixed(0)}%</b>
            </span>
            {"semantic" in recall && (
              <span className="rounded-lg bg-emerald-500/10 px-3 py-1">
                semantic <b className="text-emerald-300">{(recall.semantic * 100).toFixed(0)}%</b>
              </span>
            )}
          </div>
        )}

        {/* Toggle */}
        <div className="mb-3 flex justify-center">
          <div className="inline-flex rounded-xl border border-white/10 bg-white/5 p-1">
            <button
              onClick={() => pick("lexical")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-medium transition ${retriever === "lexical" ? "bg-cyan-500/20 text-cyan-200" : "text-slate-400 hover:text-slate-200"}`}
            >
              <Type size={15} /> Lexical (TF-IDF)
            </button>
            <button
              onClick={() => pick("semantic")}
              disabled={info && !info.semantic_available}
              className={`inline-flex items-center gap-1.5 rounded-lg px-4 py-2 text-sm font-medium transition disabled:opacity-40 ${retriever === "semantic" ? "bg-emerald-500/20 text-emerald-200" : "text-slate-400 hover:text-slate-200"}`}
            >
              <Brain size={15} /> Semantic
            </button>
          </div>
        </div>

        {/* Search */}
        <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-2 backdrop-blur">
          <div className="flex items-center gap-2">
            <Search className="ml-3 text-cyan-300/70" size={20} />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && run()}
              placeholder="Ask the knowledge base…"
              className="flex-1 bg-transparent px-2 py-3 text-base text-white placeholder:text-slate-600 outline-none"
            />
            <button
              onClick={() => run()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-500 px-5 py-3 text-sm font-semibold text-white disabled:opacity-60"
            >
              {loading ? <Loader2 className="animate-spin" size={18} /> : <Search size={18} />}
              Search
            </button>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap justify-center gap-2">
          {SAMPLES.map((s) => (
            <button
              key={s}
              onClick={() => run(s)}
              className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs text-slate-400 hover:bg-white/10"
            >
              {s}
            </button>
          ))}
        </div>

        {/* Results */}
        <AnimatePresence mode="wait">
          {resp && (
            <motion.div
              key={q + retriever}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="mt-8 space-y-3"
            >
              {resp.ok && resp.results && resp.results.length === 0 && (
                <div className="rounded-2xl border border-white/10 bg-white/5 p-8 text-center text-slate-400">
                  Nothing cleared the relevance gate — the system declines rather
                  than return a weak match.
                </div>
              )}
              {resp.results?.map((h, i) => (
                <motion.div
                  key={`${h.doc_id}-${i}`}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.05 }}
                  className="rounded-2xl border border-white/10 bg-white/[0.04] p-5 backdrop-blur"
                >
                  <div className="mb-2 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-white">{h.title}</span>
                      <span className="rounded-md bg-white/5 px-2 py-0.5 font-mono text-[11px] text-slate-400">
                        {h.doc_id}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-white/10">
                        <div
                          className={`h-full rounded-full ${retriever === "semantic" ? "bg-emerald-400" : "bg-cyan-400"}`}
                          style={{ width: `${Math.min(100, h.score * 130)}%` }}
                        />
                      </div>
                      <span className="font-mono text-[11px] text-slate-500">{h.score.toFixed(3)}</span>
                    </div>
                  </div>
                  <p className="text-sm leading-relaxed text-slate-300">{h.text}</p>
                </motion.div>
              ))}
            </motion.div>
          )}
        </AnimatePresence>

        <footer className="mt-16 text-center text-xs text-slate-600">
          Try “biggest planet” on lexical vs semantic — lexical misses
          “largest”, semantic finds it. Measured, not vibes.
        </footer>
      </div>
    </div>
  );
}
