import palette from "./routerColors.json";
import type { Mode, RouterId } from "./data";

export const ROUTER_COLORS = Object.fromEntries(
  Object.entries(palette.routers).map(([k, v]) => [k, v.color]),
) as Record<RouterId, string>;
export const ROUTER_NAMES = Object.fromEntries(
  Object.entries(palette.routers).map(([k, v]) => [k, v.name]),
) as Record<RouterId, string>;
export const RIGHT_COLOR = palette.outcomes.right.color;
export const WRONG_COLOR = palette.outcomes.wrong.color;

export const MODE_NAMES: Record<Mode, string> = { qo: "Query only", qa: "Query + answer" };
export const MODE_HELP: Record<Mode, string> = {
  qo: "The router sees only the question and decides before any model runs.",
  qa: "The router also reads the model's answer, so every model up to the accepted one has to run.",
};
export const PAPER_URL = "/paper.pdf";
export const REPO_URL = "https://github.com/prith27/jev-routing";
