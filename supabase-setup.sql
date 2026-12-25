-- AlignMate CSU — Complete Supabase Database Schema
-- Run this in Supabase Dashboard -> SQL Editor -> New Query

-- 1. PROFILES TABLE
CREATE TABLE IF NOT EXISTS public.profiles (
  id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
  email TEXT NOT NULL,
  first_name TEXT NOT NULL,
  last_name TEXT NOT NULL,
  id_number TEXT,
  age INTEGER,
  avatar TEXT DEFAULT '/avatars/soldier.png',
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

-- 2. SCAN HISTORY TABLE
CREATE TABLE IF NOT EXISTS public.scan_history (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  posture_type TEXT NOT NULL,
  score INTEGER NOT NULL,
  success BOOLEAN NOT NULL DEFAULT FALSE,
  feedback TEXT,
  scan_date TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

-- 3. WEEKLY PROGRESS TABLE
CREATE TABLE IF NOT EXISTS public.weekly_progress (
  id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
  user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  week_start_date DATE NOT NULL,
  week_end_date DATE NOT NULL,
  total_scans INTEGER DEFAULT 0,
  successful_scans INTEGER DEFAULT 0,
  average_score DECIMAL(5,2) DEFAULT 0,
  created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  updated_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
  UNIQUE(user_id, week_start_date)
);

-- 4. INDEXES
CREATE INDEX IF NOT EXISTS idx_scan_history_user_id ON public.scan_history(user_id);
CREATE INDEX IF NOT EXISTS idx_scan_history_created_at ON public.scan_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_scan_history_scan_date ON public.scan_history(scan_date DESC);
CREATE INDEX IF NOT EXISTS idx_weekly_progress_user_week ON public.weekly_progress(user_id, week_start_date);

-- 5. ENABLE ROW LEVEL SECURITY (RLS)
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.scan_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.weekly_progress ENABLE ROW LEVEL SECURITY;

-- Profiles policies
DROP POLICY IF EXISTS "Users can view own profile" ON public.profiles;
CREATE POLICY "Users can view own profile"
  ON public.profiles FOR SELECT
  USING (auth.uid() = id);

DROP POLICY IF EXISTS "Users can insert own profile" ON public.profiles;
CREATE POLICY "Users can insert own profile"
  ON public.profiles FOR INSERT
  WITH CHECK (auth.uid() = id);

DROP POLICY IF EXISTS "Users can update own profile" ON public.profiles;
CREATE POLICY "Users can update own profile"
  ON public.profiles FOR UPDATE
  USING (auth.uid() = id);

-- Scan history policies
DROP POLICY IF EXISTS "Users can view own scans" ON public.scan_history;
CREATE POLICY "Users can view own scans"
  ON public.scan_history FOR SELECT
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own scans" ON public.scan_history;
CREATE POLICY "Users can insert own scans"
  ON public.scan_history FOR INSERT
  WITH CHECK (auth.uid() = user_id);

-- Weekly progress policies
DROP POLICY IF EXISTS "Users can view own weekly progress" ON public.weekly_progress;
CREATE POLICY "Users can view own weekly progress"
  ON public.weekly_progress FOR SELECT
  USING (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can insert own weekly progress" ON public.weekly_progress;
CREATE POLICY "Users can insert own weekly progress"
  ON public.weekly_progress FOR INSERT
  WITH CHECK (auth.uid() = user_id);

DROP POLICY IF EXISTS "Users can update own weekly progress" ON public.weekly_progress;
CREATE POLICY "Users can update own weekly progress"
  ON public.weekly_progress FOR UPDATE
  USING (auth.uid() = user_id);

-- 6. SAFE KEEP-ALIVE PING FUNCTION (works cleanly with RLS enabled)
CREATE OR REPLACE FUNCTION public.keep_alive_ping()
RETURNS TEXT
LANGUAGE sql
SECURITY DEFINER
AS $$
  SELECT 'ok'::TEXT;
$$;

GRANT EXECUTE ON FUNCTION public.keep_alive_ping() TO anon, authenticated;
