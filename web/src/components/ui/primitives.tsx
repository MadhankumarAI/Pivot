import * as React from "react"
import * as TabsPrimitive from "@radix-ui/react-tabs"
import * as ScrollAreaPrimitive from "@radix-ui/react-scroll-area"
import * as ProgressPrimitive from "@radix-ui/react-progress"
import * as SwitchPrimitive from "@radix-ui/react-switch"
import * as TooltipPrimitive from "@radix-ui/react-tooltip"
import { Slot } from "@radix-ui/react-slot"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "@/lib/utils"

/* ---------- Button ---------- */
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-[2px] text-[11px] font-medium uppercase tracking-[.12em] transition-all duration-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-50 active:scale-[0.97] [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:brightness-110 hover:-translate-y-px",
        glass: "glass hover:border-primary hover:text-primary",
        ghost: "hover:bg-accent hover:text-accent-foreground",
        outline: "border border-border bg-card/60 backdrop-blur hover:bg-accent",
      },
      size: { default: "h-10 px-4", sm: "h-8 px-3 text-[10px]", lg: "h-12 px-6 text-xs", icon: "h-9 w-9" },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
)
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> { asChild?: boolean }
export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(({ className, variant, size, asChild, ...p }, ref) => {
  const C = asChild ? Slot : "button"
  return <C ref={ref} className={cn(buttonVariants({ variant, size }), className)} {...p} />
})
Button.displayName = "Button"

/* ---------- Card ---------- */
export const Card = React.forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(({ className, ...p }, ref) => (
  <div ref={ref} className={cn("rounded-[2px] border bg-card/70 text-card-foreground backdrop-blur-md", className)} {...p} />
))
Card.displayName = "Card"
export const CardHeader = ({ className, ...p }: React.HTMLAttributes<HTMLDivElement>) => <div className={cn("flex items-start justify-between gap-3 p-5 pb-3", className)} {...p} />
export const CardTitle = ({ className, ...p }: React.HTMLAttributes<HTMLHeadingElement>) => <h3 className={cn("text-sm font-semibold tracking-tight", className)} {...p} />
export const CardDescription = ({ className, ...p }: React.HTMLAttributes<HTMLParagraphElement>) => <p className={cn("text-xs text-muted-foreground", className)} {...p} />
export const CardContent = ({ className, ...p }: React.HTMLAttributes<HTMLDivElement>) => <div className={cn("p-5 pt-2", className)} {...p} />

/* ---------- Badge ---------- */
const badgeVariants = cva("inline-flex items-center gap-1 rounded-[2px] border px-2 py-0.5 text-[9.5px] font-medium uppercase tracking-[.14em]", {
  variants: {
    variant: {
      default: "border-transparent bg-accent text-accent-foreground",
      ok: "border-ok/20 bg-ok/10 text-ok",
      warn: "border-warn/25 bg-warn/10 text-warn",
      bad: "border-bad/20 bg-bad/10 text-bad",
      outline: "text-muted-foreground",
    },
  },
  defaultVariants: { variant: "default" },
})
export function Badge({ className, variant, ...p }: React.HTMLAttributes<HTMLSpanElement> & VariantProps<typeof badgeVariants>) {
  return <span className={cn(badgeVariants({ variant }), className)} {...p} />
}

/* ---------- Tabs ---------- */
export const Tabs = TabsPrimitive.Root
export const TabsList = ({ className, ...p }: React.ComponentProps<typeof TabsPrimitive.List>) => (
  <TabsPrimitive.List className={cn("inline-flex h-9 items-center border border-border bg-card/60 p-0", className)} {...p} />
)
export const TabsTrigger = ({ className, ...p }: React.ComponentProps<typeof TabsPrimitive.Trigger>) => (
  <TabsPrimitive.Trigger className={cn("inline-flex h-full items-center justify-center rounded-none border-r border-border px-3 text-[10px] font-medium uppercase tracking-[.14em] text-muted-foreground transition-all last:border-r-0 hover:text-foreground data-[state=active]:bg-primary data-[state=active]:text-primary-foreground", className)} {...p} />
)
export const TabsContent = ({ className, ...p }: React.ComponentProps<typeof TabsPrimitive.Content>) => <TabsPrimitive.Content className={cn("mt-3 focus-visible:outline-none", className)} {...p} />

/* ---------- ScrollArea ---------- */
export const ScrollArea = ({ className, children, ...p }: React.ComponentProps<typeof ScrollAreaPrimitive.Root>) => (
  <ScrollAreaPrimitive.Root className={cn("relative overflow-hidden", className)} {...p}>
    <ScrollAreaPrimitive.Viewport className="h-full w-full rounded-[inherit] [&>div]:!block">{children}</ScrollAreaPrimitive.Viewport>
    <ScrollAreaPrimitive.Scrollbar orientation="vertical" className="flex w-2 touch-none select-none p-[1px]">
      <ScrollAreaPrimitive.Thumb className="relative flex-1 rounded-full bg-border" />
    </ScrollAreaPrimitive.Scrollbar>
  </ScrollAreaPrimitive.Root>
)

/* ---------- Progress ---------- */
export const Progress = ({ className, value, indicatorClassName, ...p }: React.ComponentProps<typeof ProgressPrimitive.Root> & { indicatorClassName?: string }) => (
  <ProgressPrimitive.Root className={cn("relative h-[5px] w-full overflow-hidden rounded-none bg-muted", className)} value={value} {...p}>
    <ProgressPrimitive.Indicator className={cn("h-full bg-primary transition-all duration-700 ease-out", indicatorClassName)} style={{ width: `${value ?? 0}%` }} />
  </ProgressPrimitive.Root>
)

/* ---------- Switch ---------- */
export const Switch = ({ className, ...p }: React.ComponentProps<typeof SwitchPrimitive.Root>) => (
  <SwitchPrimitive.Root className={cn("peer inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border border-transparent bg-muted transition-colors data-[state=checked]:bg-primary", className)} {...p}>
    <SwitchPrimitive.Thumb className="pointer-events-none block h-4 w-4 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[18px]" />
  </SwitchPrimitive.Root>
)

/* ---------- Tooltip ---------- */
export const TooltipProvider = TooltipPrimitive.Provider
export function Tip({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <TooltipPrimitive.Root delayDuration={150}>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content sideOffset={6} className="z-50 rounded-[2px] bg-foreground px-2 py-1 text-xs text-background">{label}</TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  )
}
