import { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'com.alignmate.csu',
  appName: 'AlignMate CSU',
  webDir: 'dist',
  server: {
    androidScheme: 'https'
  },
  plugins: {
    CapacitorHttp: {
      enabled: true
    }
  },
  // Include installed native plugins
  includePlugins: [
    '@capacitor/filesystem'
  ]
};

export default config;
