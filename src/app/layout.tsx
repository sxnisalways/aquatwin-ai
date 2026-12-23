import type { Metadata, Viewport } from "next";
import "./globals.css";

export const viewport: Viewport = {
  themeColor: "#0B192C",
};

export const metadata: Metadata = {
  title: "AquaTwin AI — Physics-Informed Wastewater Digital Twin",
  description:
    "Metcalf & Eddy Activated Sludge Sizing Calculator, Thai Industrial Effluent Standard B.E. 2560 Checker, IWA BSM2 Digital Twin, Pure TypeScript Exact TreeSHAP Soft-Sensor, and AI Aeration Optimizer.",
  manifest: "/manifest.webmanifest",
  appleWebApp: {
    capable: true,
    statusBarStyle: "black-translucent",
    title: "AquaTwin AI",
  },
  icons: {
    icon: [
      { url: "/favicon.ico", sizes: "32x32", type: "image/x-icon" },
      { url: "/icon.svg", type: "image/svg+xml" },
    ],
    apple: [{ url: "/apple-icon.png", sizes: "180x180", type: "image/png" }],
  },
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
