// Number formatting shared across views.

function scaled(value: number, units: string[], base: number, digits: number): string {
  let v = value;
  let i = 0;
  while (Math.abs(v) >= base && i < units.length - 1) {
    v /= base;
    i += 1;
  }
  const text = i === 0 ? String(Math.round(v)) : v.toPrecision(digits);
  return `${Number(text)}${units[i]}`;
}

export const count = (n: number) => scaled(n, ["", "K", "M", "B", "T"], 1000, 3);
export const bytes = (n: number) => scaled(n, [" B", " KB", " MB", " GB", " TB"], 1024, 3);
export const integer = (n: number) => n.toLocaleString("en-US");
export const shape = (s: number[]) => (s.length ? s.map(integer).join(" × ") : "scalar");
export const percent = (n: number) => `${Number((n * 100).toPrecision(3))}%`;

/** A number at four significant figures, switching to exponents at the extremes. */
export function num(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  if (value === 0) return "0";
  const magnitude = Math.abs(value);
  if (magnitude >= 1e6 || magnitude < 1e-4) return value.toExponential(digits - 2).replace("e", "e");
  return String(Number(value.toPrecision(digits)));
}
