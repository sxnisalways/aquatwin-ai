import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AquaTwin AI — V1 Wastewater Engineering Workbench",
  description:
    "Metcalf & Eddy Activated Sludge Sizing Calculator, Thai Industrial Effluent Standard B.E. 2560 Compliance Checker, and Pure TypeScript TreeSHAP Soft-Sensor Interface (Portfolio V1 Foundation).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="th">
      <body className="min-h-screen bg-slate-50 font-sans text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
