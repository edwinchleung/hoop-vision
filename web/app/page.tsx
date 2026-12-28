import { CreatorForm } from "@/components/creator-form";

export default function CreatorPage() {
  return (
    <div className="mx-auto max-w-3xl px-4 py-8 sm:px-6 sm:py-10">
      <header className="mb-8">
        <h1 className="text-2xl font-semibold tracking-tight text-court-cream">
          Creator
        </h1>
        <p className="mt-2 max-w-2xl text-base leading-relaxed text-court-muted">
          Upload a jumpshot clip, lock the shooter, and review motion match
          results with pose playback.
        </p>
      </header>
      <CreatorForm />
    </div>
  );
}