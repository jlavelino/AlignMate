/**
 * Vercel Cron Job - Supabase Keep-Alive
 * 
 * This API route is designed to be called by Vercel Cron Jobs
 * to keep the Supabase database active.
 * 
 * Setup in Vercel:
 * 1. Add this file to your project
 * 2. Configure cron job in vercel.json
 * 3. Deploy to Vercel
 */

import { createClient } from '@supabase/supabase-js'

// Supabase configuration from environment variables
const supabaseUrl = process.env.VITE_SUPABASE_URL || process.env.SUPABASE_URL
const supabaseKey = process.env.VITE_SUPABASE_ANON_KEY || process.env.SUPABASE_ANON_KEY

if (!supabaseUrl || !supabaseKey) {
  throw new Error('Missing Supabase environment variables (VITE_SUPABASE_URL / VITE_SUPABASE_ANON_KEY)')
}

const supabase = createClient(supabaseUrl, supabaseKey)

export default async function handler(req, res) {
  // Only allow GET requests
  if (req.method !== 'GET') {
    return res.status(405).json({ 
      error: 'Method not allowed',
      message: 'Only GET requests are supported'
    })
  }

  try {
    console.log('🏥 Keep-alive: Starting Supabase ping...')
    
    // Prefer lightweight RPC ping (works cleanly with RLS enabled)
    let { data, error } = await supabase.rpc('keep_alive_ping')

    // Fallback to profiles query if keep_alive_ping RPC is not yet created
    if (error) {
      console.warn('⚠️ RPC keep_alive_ping unavailable, trying profiles query:', error.message)
      const fallback = await supabase
        .from('profiles')
        .select('id', { count: 'exact', head: true })
      data = fallback.data
      error = fallback.error
    }
    
    if (error) {
      console.error('❌ Keep-alive query failed:', error.message)
      
      // Try a simpler query as fallback
      console.log('🔄 Trying fallback query...')
      const { error: fallbackError } = await supabase.auth.getSession()
      
      if (fallbackError) {
        console.error('❌ Fallback query also failed:', fallbackError.message)
        return res.status(500).json({
          success: false,
          error: 'Both primary and fallback queries failed',
          timestamp: new Date().toISOString()
        })
      }
    }
    
    const timestamp = new Date().toISOString()
    console.log(`✅ Keep-alive successful at: ${timestamp}`)
    
    return res.status(200).json({
      success: true,
      message: 'Supabase database kept alive successfully',
      timestamp,
      query_result: data ? 'Data received' : 'No data',
      service: 'Vercel Cron Job'
    })
    
  } catch (error) {
    console.error('💥 Unexpected error:', error)
    
    return res.status(500).json({
      success: false,
      error: error.message,
      timestamp: new Date().toISOString(),
      service: 'Vercel Cron Job'
    })
  }
}