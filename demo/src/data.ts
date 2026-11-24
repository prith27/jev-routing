export type Mode = "qo" | "qa";
export type RouterId = "jev" | "openai_decisions" | "luna_stated" | "trained" | "dataset_id";

export interface Query {
  id: string;
  ds: string;
  hard: boolean;
  solv: boolean;
  correct: number[];
  cost: number[];
  text?: string;
}

export interface DemoData {
  models: string[];
  routers: RouterId[];
  routerNames: Record<RouterId, string>;
  curated: string[];
  nTest: number;
  queries: Query[];
  scores: Record<RouterId, Record<Mode, number[][]>>;
  routerCost: Record<RouterId, Record<Mode, number[][]>>;
  paperWithinRung: Record<RouterId, Record<Mode, Record<"hard" | "regular", number>>>;
}

export async function loadData(): Promise<DemoData> {
  const res = await fetch("/data.json");
  if (!res.ok) throw new Error(`could not load data.json (${res.status})`);
  return res.json();
}
