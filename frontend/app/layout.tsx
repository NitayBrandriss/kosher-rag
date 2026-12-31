import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "מדריך השגחת כשרות בצה״ל",
  description: "דמו לימודי שעונה רק מתוך מדריך השגחת הכשרות בצה״ל.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="he" dir="rtl">
      <body>{children}</body>
    </html>
  );
}
