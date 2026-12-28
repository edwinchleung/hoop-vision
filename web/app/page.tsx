import { CreatorForm } from "@/components/creator-form";
import { PageFrame } from "@/components/page-frame";
import { PageHeader } from "@/components/ui/page-header";

export default function CreatorPage() {
  return (
    <PageFrame>
      <PageHeader
        title="Creator"
        description="Upload a jumpshot clip, lock the shooter, and review motion match results with pose playback."
      />
      <CreatorForm />
    </PageFrame>
  );
}
