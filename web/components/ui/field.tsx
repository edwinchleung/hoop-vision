import { Label } from "@/components/ui/label";
import { cn } from "@/lib/cn";

type FieldProps = {
  id: string;
  label: string;
  children: React.ReactNode;
  className?: string;
};

/** Labeled wrapper that associates `htmlFor` with the child control id. */
export function Field({ id, label, children, className }: FieldProps) {
  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <Label htmlFor={id} id={`${id}-label`} className="text-sm font-medium text-ink">
        {label}
      </Label>
      {children}
    </div>
  );
}
