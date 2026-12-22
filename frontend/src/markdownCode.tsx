import { CodeBlock, languageOf } from "@amy-workspaice/suite/code";
import "@amy-workspaice/suite/code.css";
import { isDiagram } from "@amy-workspaice/suite/diagram";
import type { Element, ElementContent } from "hast";
import type { ReactNode } from "react";

function textOf(node: ElementContent): string {
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(textOf).join("");
  return "";
}

/**
 * A fenced code block in a chat reply (AMY-187): highlighted, or drawn as a diagram for
 * ``mermaid``. Diagrams are drawn once the reply has finished, not while it streams in.
 */
export function MarkdownPre({ node, children, drawDiagrams }: { node?: Element; children?: ReactNode; drawDiagrams: boolean }) {
  const code = node?.children.find((c): c is Element => c.type === "element" && c.tagName === "code");
  if (!code) return <pre>{children}</pre>;
  const classes = code.properties?.className;
  const language = languageOf(Array.isArray(classes) ? classes.join(" ") : String(classes ?? ""));
  const source = code.children.map(textOf).join("").replace(/\n$/, "");
  return <CodeBlock code={source} language={isDiagram(language) && !drawDiagrams ? "" : language} />;
}
